"""
Етап 5 — decision/live_gate.py [Архітектурне рішення] (§16, §8 «Керування»)

Явний критерій готовності символу до переходу з dry-run у live. Система лише ПОКАЗУЄ,
чи виконані передумови (дашборд робить кнопку «Дозволити live» активною лише коли всі
три зелені); саме вмикання live лишається ручною дією оператора.

Три критерії (конфіг `gate.*`, дефолти = ТЗ п. 16):
  1. min_dryrun_days          — повних діб від першого запуску dry-run по символу
                                (`symbol_dryrun_state.started_at`, не скидається);
  2. min_dryrun_trades        — угод, що пройшли ВЕСЬ пайплайн у dry-run, тобто
                                `DecisionEngine.accepted == True` (а не `broker.submit_order`,
                                бо в dry-run `_order.csv` не пишеться). Рахуються і відкриті,
                                і закриті — це лічильник проходження пайплайна;
  3. max_dryrun_drawdown_pct  — максимальна просадка симульованої еквіті-кривої.

=========================== Симуляція dry-run PnL ===========================
Dry-run угода нікуди не виконується, тож її результат симулюється тим самим кодом, що й
у бектесті (`backtest.engine.simulate_trade_outcome`: SL/TP/time_stop, песимістично при
одночасному зачепленні), але на ЖИВОМУ потоці M15-барів: `settle_dryrun_trades()`
викликається runner-ом на кожному новому M15-барі й закриває відкриті dry-run угоди, щойно
з'являється бар із SL/TP/дедлайном. Симуляція стартує з бару ПІСЛЯ того, на якому ухвалено
рішення (`decided_bar_time`), а не після бару сигналу: підтвердження (Модуль 4) приходить
на 1..w барів пізніше за сигнал, і дивитись у ці бари було б lookahead. [Інженерне рішення]

Припущення, спільні з бектестом: вхід виконується по `entry_price` одразу (без перевірки,
що ціна до нього дійде), без спреду/проковзування — реальний slippage видно лише в
`slippage_*.md` (§6.4), у gate його немає.

Еквіті-крива: fixed-fractional, складна — на кожну закриту угоду
`equity *= 1 + pnl_r * risk_pct` (`risk_pct` — частка еквіті, яку ця угода ризикувала на
момент рішення). Просадка = максимум `(peak - equity) / peak` по кривій, що стартує з 1.0.
Враховуються лише ЗАКРИТІ угоди (плаваючий PnL відкритих невідомий).

Fail-closed: якщо просадку оцінити нема на чому (немає закритих угод) — критерій НЕ
виконано, а не «0% < ліміту». Відсутність даних не є доказом безпеки.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

from backtest.engine import simulate_trade_outcome
from config.symbol_configs import AppConfig
from data.loader import Bar
from state.store import StateStore

# Дефолти = ТЗ п. 16; ті самі значення лежать у settings.yaml (gate.*)
DEFAULT_MIN_DRYRUN_DAYS = 30
DEFAULT_MIN_DRYRUN_TRADES = 20
DEFAULT_MAX_DRYRUN_DRAWDOWN_PCT = 0.10

CRIT_DAYS = "min_dryrun_days"
CRIT_TRADES = "min_dryrun_trades"
CRIT_DRAWDOWN = "max_dryrun_drawdown_pct"


@dataclass(frozen=True)
class Criterion:
    """Один критерій gate. `passed`/`detail` — те, що читає дашборд (dashboard/data_access.py)."""
    passed: bool
    detail: str
    actual: Optional[float]
    required: float


@dataclass(frozen=True)
class GateStatus:
    symbol: str
    criteria: dict[str, Criterion]
    closed_trades: int = 0
    total_r: float = 0.0
    dryrun_started_at: Optional[str] = None

    @property
    def all_passed(self) -> bool:
        """True лише коли ВСІ критерії виконано (порожній набір = False)."""
        return bool(self.criteria) and all(c.passed for c in self.criteria.values())

    @property
    def live_switch_enabled(self) -> bool:
        return self.all_passed

    @property
    def blockers(self) -> list[str]:
        """Людські причини, чому live заблоковано (порожньо, якщо gate пройдено)."""
        return [f"{name}: {c.detail}" for name, c in self.criteria.items() if not c.passed]


# ---------------------------------------------------------------------------
# Параметри
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateParams:
    min_days: int
    min_trades: int
    max_drawdown: float


def gate_params(config: AppConfig) -> GateParams:
    return GateParams(
        min_days=int(config.get("gate", CRIT_DAYS, default=DEFAULT_MIN_DRYRUN_DAYS)),
        min_trades=int(config.get("gate", CRIT_TRADES, default=DEFAULT_MIN_DRYRUN_TRADES)),
        max_drawdown=float(config.get("gate", CRIT_DRAWDOWN, default=DEFAULT_MAX_DRYRUN_DRAWDOWN_PCT)),
    )


# ---------------------------------------------------------------------------
# Еквіті / просадка
# ---------------------------------------------------------------------------

def max_drawdown(trades: Iterable[tuple[float, float]]) -> float:
    """Максимальна просадка складної еквіті-кривої. `trades` — (pnl_r, risk_pct) у порядку
    закриття. Крива стартує з 1.0; повертає частку в [0, 1] (0.10 = 10%).
    Якщо еквіті впало до нуля чи нижче — 1.0 (повна просадка)."""
    equity = peak = 1.0
    worst = 0.0
    for pnl_r, risk_pct in trades:
        equity *= 1.0 + pnl_r * risk_pct
        if equity <= 0.0:
            return 1.0
        peak = max(peak, equity)
        worst = max(worst, (peak - equity) / peak)
    return worst


def _parse_utc(iso: str) -> datetime:
    dt = datetime.fromisoformat(iso)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

def check_gate_criteria(
    symbol: str, config: AppConfig, store: StateStore, now: Optional[datetime] = None,
) -> GateStatus:
    """Рахує три критерії §16 для символу з того, що вже лежить у SQLite."""
    params = gate_params(config)
    now = now or datetime.now(timezone.utc)

    # 1) діб у dry-run
    started_at = store.get_dryrun_started_at(symbol)
    if started_at is None:
        days_crit = Criterion(False, "dry-run по символу ще не запускався (0 діб)", 0.0, float(params.min_days))
    else:
        days = max(0, (now - _parse_utc(started_at)).days)      # повні доби (не округлюємо вгору)
        days_crit = Criterion(
            days >= params.min_days, f"{days} із {params.min_days} діб у dry-run", float(days), float(params.min_days),
        )

    # 2) угод, що пройшли повний пайплайн
    n_trades = store.count_dryrun_trades(symbol)
    trades_crit = Criterion(
        n_trades >= params.min_trades, f"{n_trades} із {params.min_trades} угод", float(n_trades), float(params.min_trades),
    )

    # 3) просадка симульованої еквіті-кривої (fail-closed без закритих угод)
    closed = store.list_closed_dryrun_trades(symbol)
    if not closed:
        dd_crit = Criterion(
            False, "немає закритих dry-run угод — просадку оцінити неможливо", None, params.max_drawdown,
        )
        total_r = 0.0
    else:
        dd = max_drawdown((float(t["pnl_r"]), float(t["risk_pct"])) for t in closed)
        total_r = sum(float(t["pnl_r"]) for t in closed)
        dd_crit = Criterion(
            dd <= params.max_drawdown + 1e-12,
            f"{dd:.2%} при ліміті {params.max_drawdown:.2%} ({len(closed)} закритих угод)",
            dd, params.max_drawdown,
        )

    return GateStatus(
        symbol=symbol,
        criteria={CRIT_DAYS: days_crit, CRIT_TRADES: trades_crit, CRIT_DRAWDOWN: dd_crit},
        closed_trades=len(closed), total_r=total_r, dryrun_started_at=started_at,
    )


# ---------------------------------------------------------------------------
# Облік dry-run угод (викликає runner)
# ---------------------------------------------------------------------------

def ensure_dryrun_started(store: StateStore, symbol: str) -> bool:
    """Фіксує час першого запуску dry-run по символу (ідемпотентно)."""
    return store.mark_dryrun_started(symbol)


def record_dryrun_trade(
    store: StateStore, order, decided_bar_time: str, risk_pct: float,
) -> bool:
    """Запис угоди, що пройшла повний пайплайн у dry-run (`order` — execution.decision_engine.Order).
    `decided_bar_time` — останній M15-бар на момент рішення. Ідемпотентно по (symbol, bar_time)."""
    return store.record_dryrun_trade(
        order.symbol, order.bar_time, decided_bar_time, int(order.direction), order.signal_type,
        float(order.entry_price), float(order.stop_loss), float(order.take_profit), float(order.rr),
        float(risk_pct), float(order.ml_probability), float(order.tau),
    )


def settle_dryrun_trades(
    symbol: str, m15_bars: list[Bar], config: AppConfig, store: StateStore,
) -> list[dict]:
    """Закриває відкриті dry-run угоди символу, якщо в `m15_bars` уже є бар зі SL/TP/дедлайном.
    Повертає список закритих: {bar_time, exit_reason, pnl_r}. Викликається на кожному новому
    M15-барі; повторні виклики на тих самих барах нічого не міняють."""
    settled: list[dict] = []
    if not m15_bars:
        return settled
    for row in store.get_open_dryrun_trades(symbol):
        # перший бар СТРОГО після бару рішення (bar_time_raw лексикографічно впорядкований)
        start = len(m15_bars)
        while start > 0 and m15_bars[start - 1].bar_time_raw > row["decided_bar_time"]:
            start -= 1
        if start >= len(m15_bars):
            continue                                    # після рішення ще немає жодного бару
        entry, sl = float(row["entry_price"]), float(row["stop_loss"])
        trade, _ = simulate_trade_outcome(
            symbol=symbol, direction=int(row["direction"]), signal_type=row["signal_type"],
            entry_bar_time=row["bar_time"], entry_price=entry, stop_loss=sl,
            take_profit=float(row["take_profit"]), delta_sl=abs(entry - sl), rr_planned=float(row["rr"]),
            ml_probability=float(row["ml_probability"]), tau=float(row["tau"]),
            m15_bars=m15_bars, start_index=start, config=config,
        )
        if trade is None:
            continue
        store.close_dryrun_trade(
            symbol, row["bar_time"], trade.exit_bar_time, trade.exit_price, trade.exit_reason, trade.pnl_r,
        )
        settled.append({"bar_time": row["bar_time"], "exit_reason": trade.exit_reason, "pnl_r": trade.pnl_r})
    return settled
