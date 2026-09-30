"""
Етап 2 — execution/runner.py [Архітектурне рішення] (§7, §10 крок 11, §19.3, §19.5)

Оркестратор live-пайплайна. Модулі 2-12 вже готові; тут вони лише з'єднуються
в один послідовний ланцюжок на символ (той самий порядок викликів, що й у
`backtest/engine.py::_process_signal`, але причинно — без погляду в майбутнє).

Складові:
  * SymbolRunner     — пайплайн одного символу (Модулі 2 -> 3 -> 4 -> 5 -> 6 -> 7 ->
                       8 -> 9 -> 9.5 -> 12 -> 10). Усередині символу суворо
                       послідовний (RLock): новий H1 блокує M15 цього ж символу.
  * SymbolWorker     — потік символу: FileWatcher на {symbol}_H1.csv/_M15.csv +
                       завантаження барів + виклики SymbolRunner.
  * ReconcileWorker  — окремий потік: reconcile_pending_acks() + відстеження
                       закриття позицій за {symbol}_status.json.
  * PositionBook     — спільний реєстр відкритих позицій (для Модуля 9.5).
  * RuntimeControl   — спільні прапорці (аварійний стоп / вимкнений символ),
                       які runner перевіряє на кожному барі.
  * recover_state()  — відновлення після рестарту (осиротілий _order.csv,
                       реєстр позицій).

======================= Live vs бектест: різниця в часі =======================
Бектест бачить майбутні бари. Live — ні, тому:
  * Кандидат (Модуль 3) з'являється на барі `signal_index == j` (поточний
    останній бар). Дотиковий бар i перевіряється двічі — на j=i (лише
    false_breakout_1bar) і на j=i+1 (rebound / breakout / false_breakout_2bar);
    false_breakout_nbar (n<=MAX_NBAR) ловиться перевіркою старіших дотикових
    барів, що вже за рівнем (`_beyond_eps` — гілка без побічних ефектів у
    rebound_progress, тому повторні виклики безпечні). [Інженерне рішення]
  * Підтвердження (Модуль 4) потребує вікна `confirmation_window_bars` барів
    ПІСЛЯ сигналу, тож переможець tie-break ставиться в чергу `_awaiting` і
    фіналізується (Модулі 4->10), щойно `confirm_signal()` перестає повертати
    `pending`. Поки `pending` — нічого не логується (щоб не засмічувати журнал),
    фінальний запис Модуля 4 і всі наступні йдуть під тим самим ключем
    `bar_time` сигналу (§6.2 — ланцюжок завжди повний).
  * Черга `_awaiting` — лише в пам'яті процесу: при рестарті кандидати, що ще
    чекали підтвердження, губляться (безпечний бік — наказ не з'явиться).
  * H1-бари для Модулів 4/6 фільтруються так само, як у бектесті: бар доступний,
    лише якщо `bar_time + 1год <= bar_time поточного M15`.

=========================== Одна позиція на символ ===========================
Як і в бектесті: поки по символу є pending/відкрита позиція, нові сигнали не
розглядаються (`_block_reason`).

================================== Dry-run ===================================
`dry_run=True`: `_order.csv` НЕ пишеться, лічильники ризику в SQLite НЕ
змінюються; замість запису — рядок Модуля 10 `skipped / would_have_accepted`.
Одну позицію на символ імітує `PositionBook` із дедлайном Модуля 7.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from config.symbol_configs import AppConfig
from data.loader import Bar, CsvValidationError, csv_filename, load_csv
from data.watcher import FileWatcher, WatchedFile
from decision import entry_planner, live_gate, portfolio_risk, stop_engine, trade_lifecycle, trade_manager
from decision.portfolio_risk import OpenPosition
from execution import broker
from decision.decision_engine import Order, evaluate_signal_and_log
from filters import session_filter
from levels import level_engine
from scoring import probability
from signals import confirmation, pattern_classifier
from state.store import EMERGENCY_STOP_FLAG, StateStore
from utils.pipeline_log import Check, PipelineLogger

log = logging.getLogger("gerchik.runner")

# [Інженерне рішення] верхня межа пошуку false_breakout_nbar — та сама, що дефолт
# `classify_pattern(max_nbar=5)`.
MAX_NBAR = 5
# Скільки барів з кінця шукати бар сигналу за bar_time (індекси можуть зсунутись).
_FIND_INDEX_LOOKBACK = 400

_FROM_CONFIRMATION = [4, 5, 6, 7, 8, 9, 9.5, 12, 10]
_AFTER_PLANNING = [9, 9.5, 12, 10]


# ---------------------------------------------------------------------------
# Допоміжні функції
# ---------------------------------------------------------------------------

def _day_open(h1_bars_so_far: list[Bar]) -> float:
    """Open першого H1-бару поточного календарного дня (час брокера)."""
    if not h1_bars_so_far:
        return 0.0
    last_date = h1_bars_so_far[-1].bar_time_dt.date()
    result = h1_bars_so_far[-1].open
    for b in reversed(h1_bars_so_far):
        if b.bar_time_dt.date() != last_date:
            break
        result = b.open
    return result


def _closed_h1(bars_h1: list[Bar], cur: Bar) -> list[Bar]:
    """H1-бари, повністю закриті до початку M15-бару `cur` (як `h1_bars[:h1_pointer]`
    у бектесті): bar_time + 1год <= cur.bar_time."""
    limit = cur.bar_time_dt - timedelta(hours=1)
    k = len(bars_h1)
    while k > 0 and bars_h1[k - 1].bar_time_dt > limit:
        k -= 1
    return bars_h1 if k == len(bars_h1) else bars_h1[:k]


def _find_index(bars: list[Bar], bar_time_raw: str) -> Optional[int]:
    lo = max(0, len(bars) - _FIND_INDEX_LOOKBACK)
    for idx in range(len(bars) - 1, lo - 1, -1):
        if bars[idx].bar_time_raw == bar_time_raw:
            return idx
    return None


def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_order_csv(path: Path) -> Optional[dict]:
    """Розбирає `{symbol}_order.csv` (заголовок + 1 рядок) у dict; None, якщо файла
    немає або він некоректний."""
    try:
        lines = Path(path).read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return None
    if len(lines) < 2:
        return None
    header, row = lines[0].split(","), lines[1].split(",")
    if len(header) != len(row):
        return None
    data: dict[str, Any] = dict(zip(header, row))
    if "bar_time" not in data or "direction" not in data:
        return None
    try:
        data["direction"] = int(data["direction"])
    except ValueError:
        return None
    return data


# ---------------------------------------------------------------------------
# Спільний стан між потоками
# ---------------------------------------------------------------------------

class RuntimeControl:
    """Спільні прапорці керування. Runner перевіряє їх на КОЖНОМУ M15-барі.

    Етап 3: якщо передано `store`, до внутрішніх (in-memory) прапорців додаються
    прапорці з SQLite, які виставляє дашборд (окремий процес): `runtime_flags`
    (`emergency_stop`) і `symbol_enabled`. Без `store` поведінка як раніше."""

    def __init__(self, store: Optional[StateStore] = None) -> None:
        self._lock = threading.Lock()
        self._emergency = False
        self._disabled: set[str] = set()
        self._store = store

    def _store_emergency(self) -> bool:
        if self._store is None:
            return False
        try:
            return self._store.get_runtime_flag(EMERGENCY_STOP_FLAG) == "1"
        except sqlite3.Error:
            log.exception("не вдалось прочитати прапорець %s зі SQLite", EMERGENCY_STOP_FLAG)
            return False

    def _store_enabled(self, symbol: str) -> bool:
        if self._store is None:
            return True
        try:
            return self._store.is_symbol_enabled(symbol)
        except sqlite3.Error:
            log.exception("не вдалось прочитати symbol_enabled(%s) зі SQLite", symbol)
            return True

    def trigger_emergency_stop(self) -> None:
        with self._lock:
            self._emergency = True

    def clear_emergency_stop(self) -> None:
        with self._lock:
            self._emergency = False

    @property
    def emergency_stopped(self) -> bool:
        with self._lock:
            if self._emergency:
                return True
        return self._store_emergency()

    def set_symbol_enabled(self, symbol: str, enabled: bool) -> None:
        with self._lock:
            (self._disabled.discard if enabled else self._disabled.add)(symbol)

    def is_symbol_enabled(self, symbol: str) -> bool:
        with self._lock:
            if self._emergency or symbol in self._disabled:
                return False
        return (not self._store_emergency()) and self._store_enabled(symbol)


@dataclass
class _BookEntry:
    position: OpenPosition
    bar_time: str
    dry_deadline: Optional[trade_lifecycle.TradeDeadline] = None


class PositionBook:
    """Реєстр відкритих/pending позицій по символах (вхід для Модуля 9.5).
    Потокобезпечний; один запис на символ (одна позиція на символ)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _BookEntry] = {}

    def add(
        self, symbol: str, direction: int, risk_pct: float, bar_time: str,
        dry_deadline: Optional[trade_lifecycle.TradeDeadline] = None,
    ) -> None:
        with self._lock:
            self._entries[symbol] = _BookEntry(OpenPosition(symbol, direction, risk_pct), bar_time, dry_deadline)

    def remove(self, symbol: str) -> None:
        with self._lock:
            self._entries.pop(symbol, None)

    def remove_if(self, symbol: str, bar_time: str) -> bool:
        """Знімає запис, лише якщо це саме позиція з цим bar_time (dry-run: симулятор закрив
        угоду по SL/TP; чужу/новішу позицію символу не чіпаємо)."""
        with self._lock:
            e = self._entries.get(symbol)
            if e is not None and e.bar_time == bar_time:
                del self._entries[symbol]
                return True
            return False

    def has(self, symbol: str) -> bool:
        with self._lock:
            return symbol in self._entries

    def positions(self) -> list[OpenPosition]:
        with self._lock:
            return [e.position for e in self._entries.values()]

    def prune_expired_dry(self, symbol: str, current_bar_time: str) -> None:
        """Dry-run: 'віртуальна' позиція живе до дедлайну Модуля 7."""
        with self._lock:
            e = self._entries.get(symbol)
            if e and e.dry_deadline and trade_lifecycle.is_expired(current_bar_time, e.dry_deadline):
                del self._entries[symbol]


# ---------------------------------------------------------------------------
# SymbolRunner
# ---------------------------------------------------------------------------

@dataclass
class _Awaiting:
    candidate: pattern_classifier.PatternCandidate
    level_strength: float


class SymbolRunner:
    def __init__(
        self, symbol: str, config: AppConfig, store: StateStore, *,
        logger: Optional[PipelineLogger] = None, mt5_files_dir: Optional[Path] = None,
        dry_run: bool = False, book: Optional[PositionBook] = None,
        control: Optional[RuntimeControl] = None, bootstrapped: bool = False,
        force_live: bool = False,
    ):
        if not dry_run and mt5_files_dir is None:
            raise ValueError("SymbolRunner(dry_run=False) потребує mt5_files_dir для запису _order.csv")
        self.symbol = symbol
        self.config = config
        self.store = store
        self.logger = logger
        self.mt5_files_dir = Path(mt5_files_dir) if mt5_files_dir is not None else None
        self.dry_run = dry_run
        # §16: live лише за ЯВНОЮ дією оператора — `symbol_mode='live'` (дашборд, після gate) або
        # `--force-live` (обхід gate, лише свідомо). Без цього runner працює як dry-run (fail-closed).
        self.force_live = force_live
        self.book = book if book is not None else PositionBook()
        self.control = control if control is not None else RuntimeControl()

        self.eps = config.symbol(symbol).price_delta(config.get("levels", "eps_points"))
        self.last_h1_bar_time: Optional[str] = None
        self.consecutive_failures = 0
        self._fail_after = int(config.get("watcher", "invalid_row_fail_after", default=5))
        self._bootstrapped = bootstrapped
        self._lock = threading.RLock()          # §19.3: усередині символу — послідовно
        self._awaiting: list[_Awaiting] = []
        self._cur_bar_time = ""                 # останній M15-бар, що обробляється (для decided_bar_time dry-run угод)
        self._force_live_warned = False
        self._dryrun_start_marked = False       # Етап 5: час старту dry-run фіксуємо один раз за життя runner-а

    # ------------------------------ H1 / Модуль 2 ------------------------------

    def bootstrap_levels(self, bars_h1: list[Bar], rebuild: bool = False) -> None:
        """Первинна побудова рівнів (§19.4). Якщо рівні вже є в SQLite — нічого не
        робить (стан відновлюється, не рахується з нуля); `rebuild=True` —
        ручний повний рескан (--rebuild-levels)."""
        with self._lock:
            have = self.store.get_active_levels(self.symbol)
            if rebuild and have:
                archived = self.store.archive_all_levels(self.symbol)
                log.info("%s: --rebuild-levels, архівовано %d активних рівнів", self.symbol, archived)
                have = []
            if bars_h1 and not have:
                level_engine.build_levels_offline(bars_h1, self.symbol, self.config, self.store, self.logger)
                log.info("%s: побудовано рівні з %d H1-барів", self.symbol, len(bars_h1))
            if bars_h1:
                self.last_h1_bar_time = bars_h1[-1].bar_time_raw
            self._bootstrapped = True

    def on_new_h1_bar(self, bars_h1: list[Bar]) -> None:
        """Модуль 2 (update_on_new_h1_bar). Ідемпотентний по bar_time останнього
        бару — воркер може викликати його і з H1-, і з M15-події."""
        with self._lock:
            if not bars_h1:
                return
            newest = bars_h1[-1].bar_time_raw
            if newest == self.last_h1_bar_time:
                return
            self._guarded("H1", newest, 2, lambda: self._h1_step(bars_h1, newest))

    def _h1_step(self, bars_h1: list[Bar], newest: str) -> None:
        if not self._bootstrapped:
            self.bootstrap_levels(bars_h1)      # перший запуск без рівнів у SQLite
            return
        level_engine.update_on_new_h1_bar(bars_h1, self.symbol, self.config, self.store, self.logger)
        self.last_h1_bar_time = newest

    # --------------------------- M15 / Модулі 3 -> 10 ---------------------------

    def on_new_m15_bar(self, bars_h1: list[Bar], bars_m15: list[Bar]) -> None:
        with self._lock:
            if not bars_m15:
                return
            self._guarded(
                "M15", bars_m15[-1].bar_time_raw, 3, lambda: self._m15_step(bars_h1, bars_m15),
            )

    def _m15_step(self, bars_h1: list[Bar], m15: list[Bar]) -> None:
        symbol = self.symbol
        j = len(m15) - 1
        cur = m15[j]
        self._cur_bar_time = cur.bar_time_raw
        self.book.prune_expired_dry(symbol, cur.bar_time_raw)
        self._track_dryrun(m15)

        if not self.control.is_symbol_enabled(symbol):
            self._awaiting.clear()
            self._skip(cur.bar_time_raw, 3, "symbol_disabled_or_emergency_stop")
            return

        h1_closed = _closed_h1(bars_h1, cur)
        active = [pattern_classifier.ActiveLevel.from_row(r) for r in self.store.get_active_levels(symbol)]
        strengths = {lv.id: lv.strength for lv in active}

        # 1) кандидати, що вже дочекались кінця вікна підтвердження (старіші бари)
        self._advance_awaiting(m15, h1_closed, active, strengths)

        # 2) нові кандидати на поточному барі — лише якщо по символу немає позиції
        busy = self._busy_reason()
        if busy:
            self._skip(cur.bar_time_raw, 3, busy)
            return

        group = self._collect_candidates(m15, j, active)
        if not group:
            pattern_classifier.log_no_pattern(self.logger, symbol, "M15", cur.bar_time_raw, len(active))
            return

        tie = pattern_classifier.resolve_tie_break(group, strengths)
        if not tie.accepted:
            if self.logger and tie.reason:
                self.logger.log(
                    symbol=symbol, tf="M15", bar_time=group[0].bar_time, module=3,
                    module_name="pattern_classifier",
                    checks=[Check("competing_candidates", len(group), "<= 1 after tie-break", False)],
                    result="rejected", reason=tie.reason,
                )
            return

        winner = tie.accepted[0]
        pattern_classifier.log_pattern_winner(self.logger, symbol, "M15", winner, n_candidates=len(group))
        self._awaiting.append(_Awaiting(winner, strengths.get(winner.level_id, 0.0)))

    # ------------------------------ Модуль 3 ------------------------------

    def _touch_indices(self, m15: list[Bar], j: int, lv: pattern_classifier.ActiveLevel) -> list[int]:
        """Які бари перевіряти як 'дотикові' для рівня на поточному барі j.
        j і j-1 — завжди. Старіші (до MAX_NBAR) — лише якщо їхній close уже
        за рівнем більш ніж на ε: це гілка breakout/nbar, яка не змінює
        rebound_progress, тож повторні виклики без побічних ефектів."""
        out = []
        for i in range(max(0, j - MAX_NBAR), j + 1):
            if i < j - 1 and not pattern_classifier._beyond_eps(m15[i].close, lv.price, self.eps, lv.level_type):
                continue
            out.append(i)
        return out

    def _collect_candidates(
        self, m15: list[Bar], j: int, active: list[pattern_classifier.ActiveLevel],
    ) -> list[pattern_classifier.PatternCandidate]:
        by_level: dict[int, pattern_classifier.PatternCandidate] = {}
        for lv in active:
            for i in self._touch_indices(m15, j, lv):
                cand = pattern_classifier.classify_pattern(
                    m15, i, lv.id, lv.price, lv.level_type, self.eps, self.config, self.store, self.symbol,
                )
                if cand is None or cand.signal_index != j:
                    continue        # сигнал уже було/ще буде на іншому барі
                bias = pattern_classifier.compute_approach_bias(
                    m15, cand.touch_index, lv.price, lv.level_type, self.eps,
                )
                cand = replace(cand, approach_bias=bias)
                prev = by_level.get(lv.id)
                # tie-break (11.3.6) порівнює РІЗНІ рівні; для одного рівня лишаємо
                # найнадійніший тип, за рівної надійності — пізніший дотик
                if prev is None or self._prefer(cand, prev):
                    by_level[lv.id] = cand
        return list(by_level.values())

    @staticmethod
    def _prefer(new: pattern_classifier.PatternCandidate, old: pattern_classifier.PatternCandidate) -> bool:
        rank = pattern_classifier.SIGNAL_RELIABILITY_RANK
        if rank[new.signal_type] != rank[old.signal_type]:
            return rank[new.signal_type] < rank[old.signal_type]
        return new.touch_index > old.touch_index

    # --------------------- Модуль 4: черга підтвердження ---------------------

    def _advance_awaiting(
        self, m15: list[Bar], h1_closed: list[Bar],
        active: list[pattern_classifier.ActiveLevel], strengths: dict[int, float],
    ) -> None:
        if not self._awaiting:
            return
        still: list[_Awaiting] = []
        ready: list[tuple[_Awaiting, pattern_classifier.PatternCandidate, float]] = []
        for item in self._awaiting:
            idx = _find_index(m15, item.candidate.bar_time)
            if idx is None:
                log.warning("%s: бар сигналу %s зник із M15 CSV", self.symbol, item.candidate.bar_time)
                self._skip_many(item.candidate.bar_time, _FROM_CONFIRMATION, "upstream_rejected: signal_bar_missing_in_csv")
                continue
            cand = replace(item.candidate, signal_index=idx)
            adr = confirmation.compute_adr(h1_closed, m15[idx].bar_time_dt)
            res = confirmation.confirm_signal(cand, m15, adr, self.config)
            if res.status == "pending":
                still.append(_Awaiting(cand, item.level_strength))
            else:
                ready.append((item, cand, adr))
        self._awaiting = still

        for item, cand, adr in ready:
            self._finalize(cand, adr, item.level_strength, m15, h1_closed, active)

    # ------------------------- Модулі 4 -> 10 (фіналізація) -------------------------

    def _finalize(
        self, cand: pattern_classifier.PatternCandidate, adr: float, level_strength: float,
        m15: list[Bar], h1_closed: list[Bar], active: list[pattern_classifier.ActiveLevel],
    ) -> None:
        symbol, cfg, logger = self.symbol, self.config, self.logger
        bar_time = cand.bar_time

        block = self._block_reason()
        if block:
            self._skip_many(bar_time, _FROM_CONFIRMATION, f"upstream_rejected: {block}")
            return

        # Модуль 4
        conf = confirmation.confirm_and_log(cand, m15, h1_closed, cfg, symbol, logger, adr=adr)
        confirmed = conf.status == "confirmed"

        # Модулі 6 (SL) -> 5 (TP/RR) — порядок з README: entry -> stop -> TP-пошук
        stop = stop_engine.compute_stop(
            entry_price=cand.level_price, level_price=cand.level_price,
            direction=cand.direction, config=cfg, symbol=symbol,
        )
        plan = entry_planner.plan_entry_and_log(
            level_price=cand.level_price, level_type=cand.level_type, direction=cand.direction,
            active_levels=active, delta_sl=stop.delta_sl, config=cfg, symbol=symbol,
            bar_time=bar_time, logger=logger,
        )

        atr_ok = stop_engine.check_atr_suitability(adr, stop.delta_sl, cfg, symbol)
        day_open = _day_open(h1_closed)
        last_h1_close = h1_closed[-1].close if h1_closed else cand.level_price
        is_extreme = (
            stop_engine.is_new_local_extreme(h1_closed, len(h1_closed) - 1, cand.direction, cfg, symbol)
            if h1_closed else False
        )
        gas_left, gas_ok = stop_engine.check_gas_tank(last_h1_close, day_open, adr, is_extreme, cfg, symbol)
        stop_engine.log_stop_evaluation(
            logger, symbol, bar_time, cand.level_price, stop, plan.take_profit, adr,
            gas_left, gas_ok, gas_applicable=(cand.signal_type == "breakout"), config=cfg,
        )

        # Модуль 7
        if plan.accepted:
            trade_lifecycle.compute_deadline_and_log(bar_time, cfg, symbol, logger)
        elif logger:
            logger.skip(symbol, "M15", bar_time, 7, reason=f"upstream_rejected: entry_planner_{plan.reason}")

        # Модуль 8
        prob = probability.compute_probability_and_log(
            level_strength=level_strength, impulse_strength=conf.impulse_strength,
            approach_bias=cand.approach_bias, signal_type=cand.signal_type,
            rr=plan.rr if plan.accepted else 0.0, config=cfg, symbol=symbol,
            bar_time=bar_time, logger=logger,
        )

        if not atr_ok:
            self._skip_many(bar_time, _AFTER_PLANNING, "upstream_rejected: atr_unsuitable_instrument")
            return
        if not plan.accepted:
            self._skip_many(bar_time, _AFTER_PLANNING, f"upstream_rejected: entry_planner_{plan.reason}")
            return

        self._decide_and_commit(cand, plan, stop, prob, confirmed, gas_ok)

    def _decide_and_commit(self, cand, plan, stop, prob, confirmed: bool, gas_ok: bool) -> None:
        """Модулі 9 -> 9.5 -> 12 -> 10 + запис наказу — єдина точка синхронізації
        між символами (§19.3): 'перевірити ліміт -> записати ордер -> оновити
        лічильник' під міжсимвольним м'ютексом store.critical_section()."""
        symbol, cfg, logger = self.symbol, self.config, self.logger
        bar_time = cand.bar_time
        with self.store.critical_section():
            daily = trade_manager.check_daily_limit_and_log(
                self.store, symbol, bar_time, cfg, logger, dry_run=self._effective_dry_run(),
            )
            portfolio = portfolio_risk.check_portfolio_limit_and_log(
                self.book.positions(), symbol, cand.direction, daily.risk_pct_to_allocate,
                cfg, bar_time, logger,
            )
            session_blocked = session_filter.is_session_blocked_and_log(symbol, bar_time, cfg, logger)

            decision = evaluate_signal_and_log(
                logger, "M15",
                symbol=symbol, bar_time=bar_time, direction=cand.direction,
                entry_price=plan.entry_price, stop_loss=stop.sl, take_profit=(plan.take_profit or 0.0),
                rr=plan.rr, signal_type=cand.signal_type,
                ml_probability=prob.ml_probability, tau=prob.tau, confirmed=confirmed,
                gas_tank_ok=gas_ok, daily_limit_ok=daily.allowed,
                portfolio_limit_ok=portfolio.allowed, session_blocked=session_blocked, config=cfg,
            )
            if decision.accepted:
                self._commit(decision.order, daily.risk_pct_to_allocate)

    def _effective_dry_run(self) -> bool:
        """Fail-closed (§16). Live-запис `_order.csv` можливий ЛИШЕ коли одночасно:
        немає `--dry-run` процесу І (`symbol_mode='live'` виставлено оператором на дашборді
        після gate АБО процес запущено з `--force-live`). Немає рядка `symbol_mode` або
        SQLite недоступна -> dry-run, а не live."""
        if self.dry_run:
            return True
        try:
            mode = self.store.get_symbol_mode(self.symbol)
        except sqlite3.Error:
            log.exception("%s: не вдалось прочитати symbol_mode — fail-closed: dry-run", self.symbol)
            return True
        if mode == "live":
            return False
        if mode == "dry_run":
            return True
        if self.force_live:
            if not self._force_live_warned:
                log.warning("%s: --force-live — live БЕЗ перевірки gate (symbol_mode не задано)", self.symbol)
                self._force_live_warned = True
            return False
        return True

    def _track_dryrun(self, m15: list[Bar]) -> None:
        """Етап 5 (п. 16): (1) фіксує час першого запуску dry-run по символу; (2) закриває
        відкриті dry-run угоди, якщо новий бар зачепив SL/TP/дедлайн, і знімає їх із реєстру
        позицій (як у live це робить ReconcileWorker) — інакше dry-run блокував би символ до
        дедлайну навіть після SL/TP і недорахував би угоди відносно live. Симуляцію гоним
        незалежно від режиму: після перемикання в live старі dry-run угоди мають дозакритись."""
        if not self._dryrun_start_marked and self._effective_dry_run():
            live_gate.ensure_dryrun_started(self.store, self.symbol)
            self._dryrun_start_marked = True
        for s in live_gate.settle_dryrun_trades(self.symbol, m15, self.config, self.store):
            self.book.remove_if(self.symbol, s["bar_time"])
            log.info("%s: dry-run угоду %s закрито (%s, %+.2fR)", self.symbol, s["bar_time"], s["exit_reason"], s["pnl_r"])

    def _commit(self, order: Order, risk_pct: float) -> None:
        symbol = self.symbol
        if self._effective_dry_run():
            live_gate.record_dryrun_trade(self.store, order, self._cur_bar_time or order.bar_time, risk_pct)
            deadline = trade_lifecycle.compute_deadline(order.bar_time, self.config)
            self.book.add(symbol, order.direction, risk_pct, order.bar_time, dry_deadline=deadline)
            if self.logger:
                self.logger.log(
                    symbol=symbol, tf="M15", bar_time=order.bar_time, module=10, module_name="broker",
                    checks=[Check("dry_run", True, "_order.csv не пишеться (--dry-run)", True)],
                    result="skipped", reason="would_have_accepted",
                    extra={
                        "event": "dry_run_order", "direction": order.direction,
                        "entry_price": order.entry_price, "stop_loss": order.stop_loss,
                        "take_profit": order.take_profit, "rr": order.rr,
                        "signal_type": order.signal_type, "ml_probability": order.ml_probability,
                    },
                )
            return

        if self.store.get_order_ack(symbol, order.bar_time) is not None:
            # ідемпотентність: наказ із цим bar_time уже був (рестарт / повторна фіналізація)
            if self.logger:
                self.logger.skip(symbol, "M15", order.bar_time, 10, reason="duplicate_order_bar_time",
                                 module_name="broker", extra={"event": "submit_order"})
            return

        assert self.mt5_files_dir is not None
        # Сигнали SIGINT/SIGTERM лише виставляють stop_event (main.py) і не
        # переривають цей блок — write_order_csv -> record_order_written ->
        # record_trade_opened завершаться до виходу воркера. Для жорсткого kill
        # див. recover_state() (осиротілий _order.csv).
        broker.submit_order(order, self.mt5_files_dir, self.store, self.logger)
        trade_manager.record_trade_opened(self.store, symbol, order.bar_time, risk_pct)
        self.book.add(symbol, order.direction, risk_pct, order.bar_time)

    # ------------------------------ службове ------------------------------

    def _busy_reason(self) -> Optional[str]:
        if self.book.has(self.symbol):
            return "position_already_open"
        if self.store.get_pending_order_acks(self.symbol):
            return "order_ack_pending"
        return None

    def _block_reason(self) -> Optional[str]:
        if not self.control.is_symbol_enabled(self.symbol):
            return "symbol_disabled_or_emergency_stop"
        return self._busy_reason()

    def _skip(self, bar_time: str, module: float, reason: str) -> None:
        if self.logger:
            self.logger.skip(self.symbol, "M15", bar_time, module, reason=reason)

    def _skip_many(self, bar_time: str, modules: list, reason: str) -> None:
        if self.logger:
            self.logger.skip_modules(self.symbol, "M15", bar_time, modules, reason)

    def _guarded(self, tf: str, bar_time: str, module: float, fn: Callable[[], None]) -> None:
        """§19.5 п.3: виняток в обробці одного символу не вбиває процес — ERROR у
        лог + запис у журнал, лічильник повторних невдач, вотчер продовжує."""
        try:
            fn()
            self.consecutive_failures = 0
        except Exception as exc:  # noqa: BLE001 — навмисно широко: живий цикл не має падати
            self.consecutive_failures += 1
            reason = f"pipeline_exception: {type(exc).__name__}: {exc}"
            if self.consecutive_failures >= self._fail_after:
                reason = f"pipeline_exception_repeated ({self.consecutive_failures}x): {type(exc).__name__}: {exc}"
            log.error("%s/%s %s: %s", self.symbol, tf, bar_time, reason, exc_info=True)
            if self.logger:
                try:
                    self.logger.skip(self.symbol, tf, bar_time, 1, reason=reason, module_name="runner")
                except Exception:  # noqa: BLE001
                    log.exception("не вдалось записати помилку в pipeline-журнал")


# ---------------------------------------------------------------------------
# SymbolWorker — потік символу
# ---------------------------------------------------------------------------

class SymbolWorker(threading.Thread):
    """Один потік на символ (§19.3): FileWatcher по двох файлах символу
    (H1 першим) + завантаження барів + виклики SymbolRunner."""

    _TFS = ("H1", "M15")

    def __init__(
        self, runner: SymbolRunner, mt5_files_dir: Path, stop_event: threading.Event,
        logger: Optional[PipelineLogger] = None,
    ):
        super().__init__(name=f"worker-{runner.symbol}", daemon=False)
        self.runner = runner
        self.config = runner.config
        self.symbol = runner.symbol
        self.stop_event = stop_event
        self.logger = logger
        self.mt5_files_dir = Path(mt5_files_dir)
        sc = self.config.symbol(self.symbol)
        self._digits = sc.digits
        self._offset = self.config.broker_gmt_offset_hours
        self._paths = {tf: self.mt5_files_dir / csv_filename(self.symbol, tf) for tf in self._TFS}
        self._invalid_reported = {tf: False for tf in self._TFS}

        wcfg = self.config.get("watcher")
        files = [
            WatchedFile(path=self._paths[tf], symbol=self.symbol, timeframe=tf, expected_digits=self._digits)
            for tf in self._TFS
        ]
        self.watcher = FileWatcher(
            files, broker_gmt_offset_hours=self._offset,
            on_new_bar=self._on_new_bar, on_persistent_invalid=self._on_persistent_invalid,
            poll_interval_sec=wcfg["poll_interval_sec"], debounce_ms=wcfg["debounce_ms"],
            invalid_row_fail_after=wcfg["invalid_row_fail_after"],
        )
        self._poll_interval = float(wcfg["poll_interval_sec"])

    def _load(self, tf: str) -> list[Bar]:
        return load_csv(
            self._paths[tf], symbol=self.symbol, timeframe=tf, expected_digits=self._digits,
            broker_gmt_offset_hours=self._offset, validate_precision_on="last",
        )

    def bootstrap(self, rebuild_levels: bool = False) -> None:
        """До старту потоку: рівні (з SQLite або offline-побудова) і 'засів'
        вотчера останніми барами, щоб на старті не обробити старий бар як новий."""
        h1: list[Bar] = []
        try:
            h1 = self._load("H1")
        except (FileNotFoundError, CsvValidationError) as exc:
            log.warning("%s: H1 CSV недоступний на старті (%s) — рівні збудуються, коли з'явиться", self.symbol, exc)
        if h1 or rebuild_levels:
            self.runner.bootstrap_levels(h1, rebuild=rebuild_levels)
        elif self.runner.store.get_active_levels(self.symbol):
            self.runner._bootstrapped = True

        for tf in self._TFS:
            try:
                bars = h1 if tf == "H1" else self._load("M15")
            except (FileNotFoundError, CsvValidationError):
                continue
            if bars:
                self.watcher.files[(self.symbol, tf)].last_bar_time_raw = bars[-1].bar_time_raw
        if h1:
            self.runner.last_h1_bar_time = h1[-1].bar_time_raw

    # ---- колбеки вотчера ----

    def _on_new_bar(self, symbol: str, timeframe: str, newest: Bar) -> None:
        self._invalid_reported[timeframe] = False
        if timeframe == "H1":
            self.runner.on_new_h1_bar(self._load("H1"))
            return
        # M15: §19.3 — спершу рівні мають бути актуальні; якщо H1-подія ще не
        # дійшла (debounce/порядок файлів), доганяємо H1 тут
        h1 = self._load("H1")
        if h1 and h1[-1].bar_time_raw != self.runner.last_h1_bar_time:
            self.runner.on_new_h1_bar(h1)
        self.runner.on_new_m15_bar(h1, self._load("M15"))

    def _on_persistent_invalid(self, symbol: str, timeframe: str, message: str) -> None:
        if self._invalid_reported[timeframe]:
            return          # вотчер кличе колбек на кожному тику — пишемо раз на серію
        self._invalid_reported[timeframe] = True
        log.error("%s/%s: невалідний рядок CSV повторюється: %s", symbol, timeframe, message)
        if self.logger:
            self.logger.skip(
                symbol, timeframe, "", 1, reason="invalid_csv_row_repeated",
                module_name="data_loader", extra={"detail": message},
            )

    def run(self) -> None:
        log.info("%s: воркер запущено (dry_run=%s)", self.symbol, self.runner.dry_run)
        while not self.stop_event.is_set():
            try:
                self.watcher.poll_once()
            except Exception:  # noqa: BLE001 — помилка читання/колбека не зупиняє вотчер
                log.exception("%s: помилка в циклі вотчера", self.symbol)
            self.stop_event.wait(self._poll_interval)
        log.info("%s: воркер зупинено", self.symbol)


# ---------------------------------------------------------------------------
# ReconcileWorker — звірка виконання (§4.1, §7)
# ---------------------------------------------------------------------------

class ReconcileWorker(threading.Thread):
    """Кожні `execution.reconcile_interval_sec` (за замовчуванням 5 с):
    reconcile_pending_acks() + відстеження закриття позицій по status.json.

    Результат угоди (win/loss) для лічильника збитків поспіль береться з
    ОПЦІЙНИХ полів `_status.json`: `last_trade_result` ("win"|"loss") або
    `last_close_profit` (число). Поточний контракт EA цих полів не має — без
    них закриття позиції лише знімає її з реєстру, а результат не
    записується (WARNING у лог)."""

    def __init__(
        self, symbols: list[str], config: AppConfig, store: StateStore, mt5_files_dir: Path,
        book: PositionBook, stop_event: threading.Event, logger: Optional[PipelineLogger] = None,
    ):
        super().__init__(name="reconcile", daemon=False)
        self.symbols = symbols
        self.config = config
        self.store = store
        self.mt5_files_dir = Path(mt5_files_dir)
        self.book = book
        self.stop_event = stop_event
        self.logger = logger
        self.interval = float(config.get("execution", "reconcile_interval_sec", default=5.0))
        self._prev_open: dict[str, Optional[bool]] = {s: None for s in symbols}

    def tick(self, now: Optional[datetime] = None) -> None:
        events = broker.reconcile_pending_acks(
            self.store, self.config, self.mt5_files_dir, now=now, logger=self.logger,
        )
        for ev in events:
            if ev["status"] == "presumed_rejected_by_ea":
                self.book.remove(ev["symbol"])
        for symbol in self.symbols:
            self._track_close(symbol)

    @staticmethod
    def _result_from_status(status: dict) -> Optional[str]:
        res = status.get("last_trade_result")
        if res in ("win", "loss"):
            return res
        profit = status.get("last_close_profit")
        if isinstance(profit, (int, float)) and not isinstance(profit, bool):
            return "win" if profit > 0 else "loss"
        return None

    def _realized_r(self, status: dict, symbol: str, result: str) -> tuple[Optional[float], Optional[str]]:
        """Реалізований R угоди: `last_close_r` з `_status.json`, якщо EA його дає; інакше ОЦІНКА
        win=+rr (запланований), loss=-1. Оцінка не бачить time-stop/ручних закриттів — тому окремо
        позначається `pnl_source`."""
        r = status.get("last_close_r")
        if isinstance(r, (int, float)) and not isinstance(r, bool):
            return float(r), "ea_r"
        if result == "loss":
            return -1.0, "estimated_from_rr"
        ack = self.store.get_latest_executed_ack(symbol)
        rr = ack["rr"] if ack is not None and ack["result"] is None else None
        return (float(rr), "estimated_from_rr") if rr is not None else (None, None)

    def _loss_day(self, status: dict) -> str:
        """День закриття угоди в часі брокера (YYYY.MM.DD): з `_status.json.updated_at`
        ('2026.09.17 17:20:03'); якщо поля немає — поточний час, зсунутий на broker_gmt_offset_hours."""
        upd = status.get("updated_at")
        if isinstance(upd, str) and len(upd) >= 10 and upd[4] == "." and upd[7] == ".":
            return upd[:10]
        now_broker = datetime.now(timezone.utc) + timedelta(hours=self.config.broker_gmt_offset_hours)
        return now_broker.strftime("%Y.%m.%d")

    def _track_close(self, symbol: str) -> None:
        status = broker.read_status_json(self.mt5_files_dir, symbol)
        if status is None:
            return
        is_open = status.get("position_open") is True
        prev, self._prev_open[symbol] = self._prev_open[symbol], is_open
        if prev is True and not is_open:
            self.book.remove(symbol)
            result = self._result_from_status(status)
            if result is None:
                log.warning("%s: позицію закрито, але _status.json не містить результату угоди", symbol)
            else:
                count = trade_manager.record_trade_result(
                    self.store, symbol, result, trading_day=self._loss_day(status), config=self.config,
                )
                pnl_r, src = self._realized_r(status, symbol, result)
                self.store.record_trade_close(symbol, result, pnl_r, src)
                log.info("%s: угоду закрито (%s, R=%s [%s]), збитків поспіль: %d", symbol, result, pnl_r, src, count)

    def run(self) -> None:
        log.info("Звірка виконання запущена (інтервал %.1f с)", self.interval)
        while not self.stop_event.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                log.exception("помилка в циклі звірки виконання")
            self.stop_event.wait(self.interval)
        log.info("Звірка виконання зупинена")


# ---------------------------------------------------------------------------
# Відновлення після рестарту
# ---------------------------------------------------------------------------

def recover_state(
    symbols: list[str], config: AppConfig, store: StateStore, mt5_files_dir: Path,
    book: PositionBook, dry_run: bool = False, now: Optional[datetime] = None,
    logger: Optional[PipelineLogger] = None,
) -> dict[str, int]:
    """Викликається ДО старту потоків.

    1) Осиротілий `_order.csv`: процес міг померти (kill -9) між `write_order_csv`
       і `record_order_written`. Якщо файл свіжий (не старший за
       `execution.order_ack_timeout_min`) і ack для його bar_time немає —
       дописуємо `pending` ack і лічильник денного ризику. Старий файл ігнорується
       (це історія, а не наказ, який EA ще міг би підхопити).
    2) Реєстр позицій (Модуль 9.5): pending-ack або executed-і-досі-відкрита
       позиція -> запис у PositionBook (ризик = R_trade за конфігом).

    Лічильники ризику й активні рівні відновлює сам StateStore (SQLite) — тут
    їх перераховувати не треба."""
    now = now or datetime.now(timezone.utc)
    timeout_min = float(config.get("execution", "order_ack_timeout_min"))
    stats = {"orphans_recovered": 0, "positions_restored": 0}
    r_trade = trade_manager.risk_per_trade_pct(config)

    for symbol in symbols:
        path = broker.order_csv_path(mt5_files_dir, symbol)
        order = read_order_csv(path)
        if order is None:
            continue
        bar_time = order["bar_time"]
        ack = store.get_order_ack(symbol, bar_time)

        if ack is None and not dry_run:
            age = now - datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if age <= timedelta(minutes=timeout_min):
                store.record_order_written(symbol, bar_time, rr=_to_float(order.get("rr")))
                trade_manager.record_trade_opened(store, symbol, bar_time, r_trade)
                stats["orphans_recovered"] += 1
                log.warning("%s: відновлено осиротілий наказ %s (crash між write_order_csv і ack)", symbol, bar_time)
                if logger:
                    logger.log(
                        symbol=symbol, tf="M15", bar_time=bar_time, module=10, module_name="broker",
                        checks=[Check("orphan_order_recovered", True, "fresh _order.csv without order_ack", True)],
                        result="passed", extra={"event": "recover_orphan_order"},
                    )
                ack = store.get_order_ack(symbol, bar_time)
        if ack is None:
            continue

        still_open = False
        if ack["status"] == "executed":
            status = broker.read_status_json(mt5_files_dir, symbol)
            still_open = bool(status and status.get("position_open") is True)
        if ack["status"] == "pending" or still_open:
            book.add(symbol, order["direction"], r_trade, bar_time)
            stats["positions_restored"] += 1
    return stats
