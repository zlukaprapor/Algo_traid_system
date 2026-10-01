"""
Модуль 11 — backtest/engine.py [Архітектурне рішення]

Прогін усіх Модулів 1-10 на повній історії з розрахунком PnL по кожній
прийнятій угоді (вхід/вихід за SL/TP/`trade_lifecycle`-таймаутом), а не
"симулятор одного бару". Використовує ТУ САМУ кодову базу модулів (жоден
алгоритм тут не дублюється) — лише `execution/broker.py` (запис
`_order.csv`, читання `_status.json`) замінено на пряму симуляцію
результату угоди по майбутніх M15-барах, бо в бектесті вони вже відомі.

============================== Причинність ==============================
Це офлайн-пакетний прогін: весь масив M15/H1-барів доступний одразу,
тому Модуль 3 (`classify_pattern`) і Модуль 4 (`confirm_signal`) можуть
дивитись наперед у вже наявних даних (це коректно — вони й так написані
так, щоб приймати "поки не знаємо" (`None`/`pending`) лише коли барів
справді бракує, а тут їх нема лише в самому кінці історії). НЕЛЬЗЯ
плутати це з lookahead-помилкою: рушій ніколи не ВІДКРИВАЄ угоду раніше
за `bar_time` сигналу, і рівні (Модуль 2) оновлюються СУВОРО по мірі
проходження H1-барів (`_advance_h1`), а не наперед. ADR (Модуль 4) і так
явно відсікає майбутнє (`compute_adr`).

======================= Одна угода на символ одночасно ===================
[Інженерне рішення, ТЗ явно цього не формулює] — поки є відкрита
позиція по символу, нові сигнали для нього не розглядаються (`blocked_until_index`).
Це відповідає типовій поведінці EA (одна позиція на символ), хоча живий
контракт (п. 4) цього прямо не забороняє.

===================== Портфельний ризик у бектесті ========================
`run_backtest()` симулює ОДИН символ ізольовано; `check_portfolio_limit`
викликається з порожнім списком чужих відкритих позицій — кореляційний
ліміт (Модуль 9.5) тут враховує лише ризик самого символу. Повноцінний
багатосимвольний спільний бектест — поза межами цього модуля.

============================= Same-bar SL/TP ==============================
[Інженерне рішення] Якщо в межах одного M15-бару одночасно зачіпаються
і SL, і TP (немає внутрішньобарних тік-даних, щоб знати порядок) —
песимістичне припущення: SL спрацював першим.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Optional

from config.symbol_configs import AppConfig
from data.loader import Bar
from decision import entry_planner, portfolio_risk, trade_lifecycle, trade_manager
from decision.stop_engine import (
    check_atr_suitability, check_gas_tank, compute_stop, is_new_local_extreme, log_stop_evaluation,
)
from decision.decision_engine import Order, evaluate_signal_and_log
from filters.session_filter import is_session_blocked_and_log
from levels import level_engine
from scoring.probability import compute_probability_and_log
from signals import pattern_classifier
from signals.confirmation import compute_adr, confirm_and_log
from state.store import StateStore
from utils.pipeline_log import Check, PipelineLogger


@dataclass(frozen=True)
class ClosedTrade:
    symbol: str
    direction: int
    signal_type: str
    entry_bar_time: str
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_bar_time: str
    exit_price: float
    exit_reason: str          # "stop_loss" | "take_profit" | "time_stop"
    rr_planned: float
    pnl_r: float
    ml_probability: float
    tau: float
    # Входи Модуля 8 — щоб калібратор міг перерахувати p̂ під інші ваги без нового бектесту (п. 13.2).
    level_strength: float = 0.0
    impulse_strength: float = 0.0
    approach_bias: str = "neutral"


@dataclass
class BacktestResult:
    trades: list[ClosedTrade]
    rejected_counts: dict[str, int]
    open_at_end: int

    @property
    def win_rate(self) -> float:
        closed = [t for t in self.trades if t.pnl_r != 0]
        if not closed:
            return 0.0
        wins = sum(1 for t in closed if t.pnl_r > 0)
        return wins / len(closed)

    @property
    def total_r(self) -> float:
        return sum(t.pnl_r for t in self.trades)

    @property
    def exit_reason_counts(self) -> dict[str, int]:
        c: Counter = Counter(t.exit_reason for t in self.trades)
        return dict(c)


def _day_open(h1_bars_so_far: list[Bar]) -> float:
    """Open першого H1-бару поточного календарного дня (у часі брокера),
    рахуючи назад від останнього відомого бару — O(барів у поточному дні)."""
    if not h1_bars_so_far:
        return 0.0
    last_date = h1_bars_so_far[-1].bar_time_dt.date()
    result = h1_bars_so_far[-1].open
    for b in reversed(h1_bars_so_far):
        if b.bar_time_dt.date() != last_date:
            break
        result = b.open
    return result


def _warmup_index(h1_bars: list[Bar], first_m15_dt) -> int:
    """Скільки H1-барів уже повністю закриті (bar_time+1год <= перший M15-бар)
    до старту бектесту — саме вони йдуть у `build_levels_offline` як
    стартова історія, решта — через `update_on_new_h1_bar`."""
    idx = 0
    for b in h1_bars:
        if b.bar_time_dt + timedelta(hours=1) <= first_m15_dt:
            idx += 1
        else:
            break
    return idx


def _simulate_trade_outcome(
    symbol: str, direction: int, signal_type: str, entry_bar_time: str, entry_price: float,
    stop_loss: float, take_profit: float, delta_sl: float, rr_planned: float,
    ml_probability: float, tau: float, m15_bars: list[Bar], start_index: int, config: AppConfig,
) -> tuple[Optional[ClosedTrade], int]:
    """Йде вперед по вже відомих M15-барах (start_index — перший бар ПІСЛЯ
    сигналу) шукаючи SL/TP/дедлайн. Повертає (ClosedTrade або None, індекс
    останнього переглянутого бару) — None означає "дані закінчились,
    позиція лишилась відкритою" (не рахується як угода в PnL)."""
    deadline = trade_lifecycle.compute_deadline(entry_bar_time, config)

    for k in range(start_index, len(m15_bars)):
        bar = m15_bars[k]
        if direction > 0:
            sl_hit = bar.low <= stop_loss
            tp_hit = bar.high >= take_profit
        else:
            sl_hit = bar.high >= stop_loss
            tp_hit = bar.low <= take_profit

        if sl_hit or tp_hit:
            if sl_hit:  # песимістичне припущення при одночасному зачепленні
                trade = ClosedTrade(
                    symbol=symbol, direction=direction, signal_type=signal_type,
                    entry_bar_time=entry_bar_time, entry_price=entry_price,
                    stop_loss=stop_loss, take_profit=take_profit,
                    exit_bar_time=bar.bar_time_raw, exit_price=stop_loss, exit_reason="stop_loss",
                    rr_planned=rr_planned, pnl_r=-1.0, ml_probability=ml_probability, tau=tau,
                )
            else:
                trade = ClosedTrade(
                    symbol=symbol, direction=direction, signal_type=signal_type,
                    entry_bar_time=entry_bar_time, entry_price=entry_price,
                    stop_loss=stop_loss, take_profit=take_profit,
                    exit_bar_time=bar.bar_time_raw, exit_price=take_profit, exit_reason="take_profit",
                    rr_planned=rr_planned, pnl_r=rr_planned, ml_probability=ml_probability, tau=tau,
                )
            return trade, k

        if trade_lifecycle.is_expired(bar.bar_time_raw, deadline):
            pnl_r = direction * (bar.close - entry_price) / delta_sl if delta_sl > 0 else 0.0
            trade = ClosedTrade(
                symbol=symbol, direction=direction, signal_type=signal_type,
                entry_bar_time=entry_bar_time, entry_price=entry_price,
                stop_loss=stop_loss, take_profit=take_profit,
                exit_bar_time=bar.bar_time_raw, exit_price=bar.close, exit_reason="time_stop",
                rr_planned=rr_planned, pnl_r=pnl_r, ml_probability=ml_probability, tau=tau,
            )
            return trade, k

    return None, len(m15_bars) - 1


def find_limit_fill_index(
    direction: int, entry_price: float, take_profit: float, entry_bar_time: str,
    m15_bars: list[Bar], start_index: int, config: AppConfig,
) -> tuple[Optional[int], str]:
    """[Етап 6, усунення lookahead] Ліміт-вхід на P_entry=L.

    Наказ існує лише з `start_index` (перший бар ПІСЛЯ вікна підтвердження — раніше угода
    стартувала з бару сигналу+1, тобто всередині вікна, яке Модуль 4 вже «підглянув»).
    Виконується на першому барі, де ціна досягла L (long: low <= L; short: high >= L).
    Скасовується, якщо ціна дійшла до TP, не торкнувшись L, або сплив дедлайн life-cycle.
    Повертає (індекс бару виконання | None, причина: filled/tp_before_fill/expired_before_fill/data_end).
    На самому барі виконання SL/TP далі оцінюються песимістично (SL першим) у _simulate_trade_outcome.
    """
    deadline = trade_lifecycle.compute_deadline(entry_bar_time, config)
    for k in range(start_index, len(m15_bars)):
        bar = m15_bars[k]
        filled = bar.low <= entry_price if direction > 0 else bar.high >= entry_price
        if filled:
            return k, "filled"
        ran_away = bar.high >= take_profit if direction > 0 else bar.low <= take_profit
        if ran_away:
            return None, "tp_before_fill"
        if trade_lifecycle.is_expired(bar.bar_time_raw, deadline):
            return None, "expired_before_fill"
    return None, "data_end"


# Публічне ім'я: той самий симулятор SL/TP/time_stop застосовує dry-run gate (Етап 5, п. 16)
# до живого потоку M15-барів — щоб PnL dry-run був порівнянний з бектестом.
simulate_trade_outcome = _simulate_trade_outcome


# Модулі, що йдуть після Модуля 4 у пайплайні (п. 7/19.3: ...->8->9->9.5->12->10).
# Якщо попередній крок відхилив сигнал, решта пишуть `skipped` — журнал не має "мовчазних дір" (п. 6.1).
_DOWNSTREAM_AFTER_CONFIRMATION = [5, 6, 7, 8, 9, 9.5, 12, 10]
_DOWNSTREAM_AFTER_PLANNING = [9, 9.5, 12, 10]


def _process_signal(
    winner: pattern_classifier.PatternCandidate, level_strength: float, j: int,
    symbol: str, h1_bars: list[Bar], h1_pointer: int, m15_bars: list[Bar],
    active_levels: list[pattern_classifier.ActiveLevel], config: AppConfig, store: StateStore,
    logger: Optional[PipelineLogger] = None,
) -> tuple[Optional[ClosedTrade], str, int]:
    """Модулі 4->10 для одного вже tie-break-переможного кандидата.
    Повертає (ClosedTrade|None, reason, blocked_until_index).

    Якщо передано `logger` — кожен модуль пише рівно один запис у
    pipeline_*.jsonl (п. 6.1); модулі, до яких сигнал не дійшов, пишуть
    `skipped` з причиною. Без logger поведінка не змінюється."""
    bar_time = winner.bar_time
    reference_dt = m15_bars[j].bar_time_dt
    adr = compute_adr(h1_bars, reference_dt)
    confirmation = confirm_and_log(winner, m15_bars, h1_bars, config, symbol, logger, adr=adr)
    if confirmation.status == "pending":
        if logger:
            logger.skip_modules(symbol, "M15", bar_time, _DOWNSTREAM_AFTER_CONFIRMATION,
                                "upstream_confirmation_pending")
        return None, "confirmation_pending_insufficient_data", j + 1
    confirmed = confirmation.status == "confirmed"

    stop = compute_stop(
        entry_price=winner.level_price, level_price=winner.level_price,
        direction=winner.direction, config=config, symbol=symbol,
    )
    plan = entry_planner.plan_entry_and_log(
        level_price=winner.level_price, level_type=winner.level_type, direction=winner.direction,
        active_levels=active_levels, delta_sl=stop.delta_sl, config=config, symbol=symbol,
        bar_time=bar_time, logger=logger,
    )

    h1_so_far = h1_bars[:h1_pointer]
    atr_daily = adr
    atr_ok = check_atr_suitability(atr_daily, stop.delta_sl, config, symbol)
    day_open = _day_open(h1_so_far)
    last_h1_close = h1_so_far[-1].close if h1_so_far else winner.level_price
    is_extreme = is_new_local_extreme(h1_so_far, len(h1_so_far) - 1, winner.direction, config, symbol) if h1_so_far else False
    gas_left, gas_ok = check_gas_tank(last_h1_close, day_open, atr_daily, is_extreme, config, symbol)

    log_stop_evaluation(
        logger, symbol, bar_time, winner.level_price, stop, plan.take_profit, atr_daily,
        gas_left, gas_ok, gas_applicable=(winner.signal_type == "breakout"), config=config,
    )

    if plan.accepted:
        trade_lifecycle.compute_deadline_and_log(bar_time, config, symbol, logger)
    elif logger:
        logger.skip(symbol, "M15", bar_time, 7, reason=f"upstream_rejected: entry_planner_{plan.reason}")

    prob = compute_probability_and_log(
        level_strength=level_strength, impulse_strength=confirmation.impulse_strength,
        approach_bias=winner.approach_bias, signal_type=winner.signal_type,
        rr=plan.rr if plan.accepted else 0.0, config=config, symbol=symbol,
        bar_time=bar_time, logger=logger,
    )

    if not atr_ok:
        if logger:
            logger.skip_modules(symbol, "M15", bar_time, _DOWNSTREAM_AFTER_PLANNING,
                                "upstream_rejected: atr_unsuitable_instrument")
        return None, "atr_unsuitable_instrument", j + 1
    if not plan.accepted:
        if logger:
            logger.skip_modules(symbol, "M15", bar_time, _DOWNSTREAM_AFTER_PLANNING,
                                f"upstream_rejected: entry_planner_{plan.reason}")
        return None, f"entry_planner_{plan.reason}", j + 1

    daily_check = trade_manager.check_daily_limit_and_log(store, symbol, bar_time, config, logger)
    portfolio_check = portfolio_risk.check_portfolio_limit_and_log(
        [], symbol, winner.direction, daily_check.risk_pct_to_allocate, config, bar_time, logger,
    )
    session_blocked = is_session_blocked_and_log(symbol, bar_time, config, logger)

    decision = evaluate_signal_and_log(
        logger, "M15",
        symbol=symbol, bar_time=bar_time, direction=winner.direction,
        entry_price=plan.entry_price, stop_loss=stop.sl, take_profit=(plan.take_profit or 0.0),
        rr=plan.rr, signal_type=winner.signal_type,
        ml_probability=prob.ml_probability, tau=prob.tau, confirmed=confirmed,
        gas_tank_ok=gas_ok, daily_limit_ok=daily_check.allowed,
        portfolio_limit_ok=portfolio_check.allowed, session_blocked=session_blocked, config=config,
    )
    if not decision.accepted:
        return None, decision.reason, j + 1

    w_confirm = int(config.get("confirmation", "confirmation_window_bars"))
    fill_index, fill_status = find_limit_fill_index(
        winner.direction, plan.entry_price, plan.take_profit, winner.bar_time,
        m15_bars, j + w_confirm + 1, config,
    )
    if fill_index is None:
        if fill_status == "data_end":
            return None, "still_open_at_data_end", len(m15_bars)
        return None, f"order_{fill_status}", j + 1

    trade_manager.record_trade_opened(store, symbol, winner.bar_time, daily_check.risk_pct_to_allocate)
    closed, last_index = _simulate_trade_outcome(
        symbol=symbol, direction=winner.direction, signal_type=winner.signal_type,
        entry_bar_time=winner.bar_time, entry_price=plan.entry_price, stop_loss=stop.sl,
        take_profit=plan.take_profit, delta_sl=stop.delta_sl, rr_planned=plan.rr,
        ml_probability=prob.ml_probability, tau=prob.tau,
        m15_bars=m15_bars, start_index=fill_index, config=config,
    )
    if closed is not None:
        closed = replace(
            closed, level_strength=level_strength, impulse_strength=confirmation.impulse_strength,
            approach_bias=winner.approach_bias,
        )
        # День збитку обов'язковий: без нього last_loss_day=None, і стоп max_consecutive_losses
        # (11.8) не знімається ніколи — символ блокувався до кінця бектесту (виявлено на Етапі 6).
        trade_manager.record_trade_result(
            store, symbol, "win" if closed.pnl_r > 0 else "loss",
            trading_day=trade_manager.trading_day_from_bar_time(closed.exit_bar_time), config=config,
        )
        return closed, "accepted", last_index + 1
    return None, "still_open_at_data_end", len(m15_bars)


def run_backtest(
    symbol: str, h1_bars: list[Bar], m15_bars: list[Bar], config: AppConfig, store: StateStore,
    logger: Optional[PipelineLogger] = None, log_idle_bars: bool = False,
) -> BacktestResult:
    """Головний цикл: одна причинна прохідка по M15, з H1-рівнями, що
    оновлюються суворо по мірі проходження H1-барів."""
    if not m15_bars:
        return BacktestResult(trades=[], rejected_counts={}, open_at_end=0)

    warmup_idx = _warmup_index(h1_bars, m15_bars[0].bar_time_dt)
    if warmup_idx > 0:
        level_engine.build_levels_offline(h1_bars[:warmup_idx], symbol, config, store)
    h1_pointer = warmup_idx

    pending_by_index: dict[int, list[pattern_classifier.PatternCandidate]] = {}
    blocked_until_index = -1
    trades: list[ClosedTrade] = []
    rejected_counts: Counter = Counter()
    open_at_end = 0
    eps = config.symbol(symbol).price_delta(config.get("levels", "eps_points"))

    for j in range(len(m15_bars)):
        cur = m15_bars[j]

        while h1_pointer < len(h1_bars) and (h1_bars[h1_pointer].bar_time_dt + timedelta(hours=1)) <= cur.bar_time_dt:
            level_engine.update_on_new_h1_bar(h1_bars[: h1_pointer + 1], symbol, config, store, logger)
            h1_pointer += 1

        active_levels = [pattern_classifier.ActiveLevel.from_row(r) for r in store.get_active_levels(symbol)]

        if j >= blocked_until_index:
            for level in active_levels:
                cand = pattern_classifier.classify_pattern(
                    m15_bars, j, level.id, level.price, level.level_type, eps, config, store, symbol,
                )
                if cand:
                    bias = pattern_classifier.compute_approach_bias(
                        m15_bars, cand.touch_index, level.price, level.level_type, eps,
                    )
                    cand = replace(cand, approach_bias=bias)
                    pending_by_index.setdefault(cand.signal_index, []).append(cand)

        group = pending_by_index.pop(j, None)
        if not group:
            # На довгій історії запис "no_pattern" на кожен M15-бар — сотні тисяч рядків,
            # тому в бектесті це opt-in (log_idle_bars); live-runner пише його завжди (п. 6.1).
            if logger and log_idle_bars:
                pattern_classifier.log_no_pattern(logger, symbol, "M15", cur.bar_time_raw, len(active_levels))
            continue

        if j < blocked_until_index:
            rejected_counts["position_already_open"] += len(group)
            continue

        level_strengths = {lv.id: lv.strength for lv in active_levels}
        # Кандидат міг бути створений на одному з попередніх барів, а його рівень — заархівований
        # (refresh_levels / пруннінг) до бару сигналу: такий сигнал більше не торгується.
        stale = [c for c in group if c.level_id not in level_strengths]
        if stale:
            rejected_counts["level_archived_before_signal"] += len(stale)
            group = [c for c in group if c.level_id in level_strengths]
            if not group:
                continue
        tie_result = pattern_classifier.resolve_tie_break(group, level_strengths)
        for c in tie_result.rejected:
            rejected_counts[tie_result.reason or "tie_break_lost"] += 1

        if not tie_result.accepted:
            if logger and tie_result.reason:
                logger.log(
                    symbol=symbol, tf="M15", bar_time=group[0].bar_time, module=3, module_name="pattern_classifier",
                    checks=[Check("competing_candidates", len(group), "<= 1 after tie-break", False)],
                    result="rejected", reason=tie_result.reason,
                )
            continue

        winner = tie_result.accepted[0]
        pattern_classifier.log_pattern_winner(logger, symbol, "M15", winner, n_candidates=len(group))
        closed, reason, blocked_until_index = _process_signal(
            winner, level_strengths[winner.level_id], j, symbol, h1_bars, h1_pointer, m15_bars,
            active_levels, config, store, logger,
        )
        if closed is not None:
            trades.append(closed)
        elif reason == "still_open_at_data_end":
            open_at_end += 1
        else:
            rejected_counts[reason] += 1

    return BacktestResult(trades=trades, rejected_counts=dict(rejected_counts), open_at_end=open_at_end)
