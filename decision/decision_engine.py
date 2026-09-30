"""
Модуль 10 (частина 1) — execution/decision_engine.py

Фінальний AND-гейт перед записом `_order.csv` (11.11):
    RR >= 3                                       (11.7.4, вже перевірено в stop_engine/entry_planner)
    confirmed == true                             (11.4)
    gas_left OK                                   (11.6, лише для трендових/breakout входів)
    денний ліміт/лічильник збитків не вичерпано    (11.8, trade_manager)
    портфельний ліміт ризику не перевищено         (11.9, portfolio_risk)
    поза сесійним блок-вікном для символу          (14, session_filter)

Усі важкі обчислення (SL/TP/RR, підтвердження, ймовірність, ліміти)
відбуваються в своїх модулях (5-9.5) ДО виклику evaluate_signal() —
цей модуль лише агрегує вже готові результати в один AND і формує
`Order` для execution/broker.py. Це навмисно чиста функція (легко
тестується, легко логується п. 6.1 по кожній умові окремо).

gas_left застосовується лише до `signal_type == "breakout"` — 11.6
формулює його як фільтр "трендового входу"; rebound/false_breakout —
контр-трендові розвороти від рівня, до яких запас ходу дня не
стосується так само напряму. [Інженерне рішення, ТЗ явно цього не
розмежовує для не-breakout сигналів].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.symbol_configs import AppConfig
from utils.pipeline_log import Check, PipelineLogger

BREAKOUT_SIGNAL_TYPE = "breakout"

# Порядок перевірок — саме такий, як у 11.11, і саме в такому порядку
# логується (перша умова, що провалилась, визначає reason).
_CHECK_ORDER = (
    "rr", "confirmed", "gas_tank", "daily_limit", "portfolio_limit", "session",
)


@dataclass(frozen=True)
class Order:
    symbol: str
    bar_time: str
    direction: int
    entry_price: float
    stop_loss: float
    take_profit: float
    ml_probability: float
    tau: float
    signal_type: str
    rr: float

    def to_csv_row(self) -> str:
        """Точно 10 колонок контракту EA (п. 4), у заданому порядку."""
        return (
            f"{self.symbol},{self.bar_time},{self.direction},{self.entry_price},"
            f"{self.stop_loss},{self.take_profit},{self.ml_probability},{self.tau},"
            f"{self.signal_type},{self.rr}"
        )

    @staticmethod
    def csv_header() -> str:
        return "symbol,bar_time,direction,entry_price,stop_loss,take_profit,ml_probability,tau,signal_type,rr"


@dataclass(frozen=True)
class DecisionResult:
    accepted: bool
    reason: str
    order: Optional[Order]
    checks: dict[str, bool]


def evaluate_signal(
    symbol: str, bar_time: str, direction: int, entry_price: float, stop_loss: float,
    take_profit: float, rr: float, signal_type: str, ml_probability: float, tau: float,
    confirmed: bool, gas_tank_ok: bool, daily_limit_ok: bool, portfolio_limit_ok: bool,
    session_blocked: bool, config: AppConfig, symbol_for_rr: Optional[str] = None,
) -> DecisionResult:
    """AND-гейт 11.11. `symbol_for_rr` — якщо risk-параметри символу
    відрізняються від `symbol` (не типовий випадок, залишено для
    гнучкості); за замовчуванням = symbol."""
    rr_min = config.risk_param(symbol_for_rr or symbol, "rr_min")
    gas_tank_applicable = signal_type == BREAKOUT_SIGNAL_TYPE

    checks = {
        "rr": rr >= rr_min,
        "confirmed": confirmed,
        "gas_tank": (gas_tank_ok if gas_tank_applicable else True),
        "daily_limit": daily_limit_ok,
        "portfolio_limit": portfolio_limit_ok,
        "session": not session_blocked,
    }

    for name in _CHECK_ORDER:
        if not checks[name]:
            return DecisionResult(accepted=False, reason=f"{name}_failed", order=None, checks=checks)

    order = Order(
        symbol=symbol, bar_time=bar_time, direction=direction, entry_price=entry_price,
        stop_loss=stop_loss, take_profit=take_profit, ml_probability=ml_probability,
        tau=tau, signal_type=signal_type, rr=rr,
    )
    return DecisionResult(accepted=True, reason="accepted", order=order, checks=checks)


def evaluate_signal_and_log(logger: Optional[PipelineLogger] = None, tf: str = "M15", **kwargs) -> DecisionResult:
    """evaluate_signal(**kwargs) + рівно ОДИН запис Модуля 10 (decision_engine)
    (п. 6.1): усі 6 полів `_CHECK_ORDER` одразу — це серіалізований
    DecisionResult.checks, а не окрема логіка. kwargs — ті самі аргументи, що
    й в evaluate_signal()."""
    result = evaluate_signal(**kwargs)
    if logger:
        symbol, signal_type = kwargs["symbol"], kwargs["signal_type"]
        gas_applicable = signal_type == BREAKOUT_SIGNAL_TYPE
        checks = [
            Check(
                name, result.checks[name],
                "must be true" + (" (breakout only)" if name == "gas_tank" and not gas_applicable else ""),
                result.checks[name],
            )
            for name in _CHECK_ORDER
        ]
        extra = {
            "signal_type": signal_type, "direction": kwargs["direction"], "rr": kwargs["rr"],
            "ml_probability": kwargs["ml_probability"], "tau": kwargs["tau"],
            "entry_price": kwargs["entry_price"], "stop_loss": kwargs["stop_loss"],
            "take_profit": kwargs["take_profit"], "accepted": result.accepted,
        }
        logger.log(
            symbol=symbol, tf=tf, bar_time=kwargs["bar_time"], module=10, module_name="decision_engine",
            checks=checks, result="passed" if result.accepted else "rejected",
            reason=None if result.accepted else result.reason,
            extra=extra,
        )
    return result

