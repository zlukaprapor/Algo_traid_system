"""
Модуль 9 — decision/trade_manager.py

Мані-менеджмент і денний ризик (11.8):
    R_day    = ρ_day · Balance,   ρ_day ∈ [money_management.daily_risk_pct_min, ...max]
    N_trades = money_management.trades_per_day
    R_trade  = R_day / N_trades
Правило зупинки: max_consecutive_losses збиткових угод поспіль -> стоп
до наступного дня, незалежно від залишку R_day. Лічильники персистентні
(state/store.py), відновлюються при рестарті процесу (п. 5).

ρ_day заданий діапазоном [0.01, 0.03], як і k_sl у stop_engine.py —
[Інженерне рішення], та сама середина діапазону, той самий підхід.

Q (розмір позиції в грошах, R_trade/δ_SL) з формули 11.8 тут НЕ
рахується: EA сам визначає лот від живого балансу (п. 4, контракт EA),
Python лот не передає. Тут важливий лише R_trade як ЧАСТКА балансу
(risk_pct), яка йде в `daily_risk_counters`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.symbol_configs import AppConfig
from state.store import StateStore
from utils.pipeline_log import Check, PipelineLogger


def trading_day_from_bar_time(bar_time_raw: str) -> str:
    """'2026.09.17T17:00' -> '2026.09.17'. Формат bar_time фіксований
    (YYYY.MM.DDTHH:MM), тому просте зрізання перших 10 символів безпечне
    й не вимагає парсингу датою."""
    return bar_time_raw[:10]


def daily_risk_pct(config: AppConfig) -> float:
    """ρ_day — середина [daily_risk_pct_min, daily_risk_pct_max]."""
    lo = config.get("money_management", "daily_risk_pct_min")
    hi = config.get("money_management", "daily_risk_pct_max")
    return (lo + hi) / 2.0


def risk_per_trade_pct(config: AppConfig) -> float:
    """R_trade як частка балансу = ρ_day / N_trades."""
    n_trades = config.get("money_management", "trades_per_day")
    if n_trades <= 0:
        return 0.0
    return daily_risk_pct(config) / n_trades


@dataclass(frozen=True)
class DailyLimitCheck:
    allowed: bool
    reason: str
    risk_pct_to_allocate: float
    used_risk_pct: float
    trades_count: int
    consecutive_losses: int


def _streak_blocks(count: int, last_loss_day: Optional[str], trading_day: str, max_losses: int) -> bool:
    """11.8: `max_consecutive_losses` збитків поспіль -> стоп ДО НАСТУПНОГО ДНЯ. Стоп діє, поки
    trading_day не пізніший за день останнього збитку. Невідомий день (застарілий рядок без
    last_loss_day) -> консервативно блокуємо, як раніше."""
    if count < max_losses:
        return False
    return last_loss_day is None or trading_day <= last_loss_day


def check_daily_limit(
    store: StateStore, symbol: str, bar_time_raw: str, config: AppConfig, dry_run: bool = False,
) -> DailyLimitCheck:
    """Три умови по черзі (11.8): стоп після max_consecutive_losses (до наступного дня) ->
    ліміт угод/день -> ліміт денного ризику. Перша умова, що провалилась, визначає reason.
    `dry_run=True`: ті самі ліміти, але з dry-run джерел (`dryrun_trades`), щоб dry-run не
    приймав більше угод, ніж дозволив би live, і не чіпав live-лічильники."""
    trading_day = trading_day_from_bar_time(bar_time_raw)
    if dry_run:
        consecutive, last_loss_day = store.get_dryrun_loss_streak(symbol)
        used_risk, trades_count = store.get_dryrun_daily(symbol, trading_day)
    else:
        consecutive, last_loss_day = store.get_loss_streak(symbol)
        used_risk, trades_count = store.get_daily_risk(symbol, trading_day)

    max_losses = config.get("money_management", "max_consecutive_losses")
    if _streak_blocks(consecutive, last_loss_day, trading_day, max_losses):
        return DailyLimitCheck(False, "max_consecutive_losses_reached", 0.0, used_risk, trades_count, consecutive)

    max_trades = config.get("money_management", "trades_per_day")
    if trades_count >= max_trades:
        return DailyLimitCheck(False, "daily_trade_count_reached", 0.0, used_risk, trades_count, consecutive)

    r_trade = risk_per_trade_pct(config)
    rho_day = daily_risk_pct(config)
    if used_risk + r_trade > rho_day + 1e-12:
        return DailyLimitCheck(False, "daily_risk_budget_exceeded", 0.0, used_risk, trades_count, consecutive)

    return DailyLimitCheck(True, "ok", r_trade, used_risk, trades_count, consecutive)


def check_daily_limit_and_log(
    store: StateStore, symbol: str, bar_time_raw: str, config: AppConfig,
    logger: Optional[PipelineLogger] = None, dry_run: bool = False,
) -> DailyLimitCheck:
    """check_daily_limit() + рівно ОДИН запис Модуля 9 (п. 6.1). Значення
    береться з самого результату перевірки (не перечитується зі store вдруге —
    інакше лог міг би розійтись з рішенням)."""
    res = check_daily_limit(store, symbol, bar_time_raw, config, dry_run=dry_run)
    if logger:
        rho = daily_risk_pct(config)
        r_trade = risk_per_trade_pct(config)
        max_losses = config.get("money_management", "max_consecutive_losses")
        max_trades = config.get("money_management", "trades_per_day")
        logger.log(
            symbol=symbol, tf="M15", bar_time=bar_time_raw, module=9, module_name="trade_manager",
            checks=[
                Check("daily_risk_used_pct", res.used_risk_pct, f"used + {r_trade:.6f} <= limit",
                      res.used_risk_pct + r_trade <= rho + 1e-12),
                Check("daily_risk_limit_pct", rho, "rho_day = mid(min, max)", True),
                Check("trades_count", res.trades_count, f"< {max_trades}", res.trades_count < max_trades),
                Check("consecutive_losses", res.consecutive_losses, f"< {max_losses} (стоп діє до наступного дня)",
                      res.reason != "max_consecutive_losses_reached"),
                Check("max_consecutive_losses", max_losses, "config limit", True),
            ],
            result="passed" if res.allowed else "rejected",
            reason=None if res.allowed else res.reason,
            next_module=9.5 if res.allowed else None,
            extra={"risk_pct_to_allocate": res.risk_pct_to_allocate},
        )
    return res


def record_trade_opened(store: StateStore, symbol: str, bar_time_raw: str, risk_pct: float) -> None:
    """Викликається лише після реального прийняття угоди (Модуль 10, п. 4.1
    'executed'), не в момент простого проходження денного ліміту — інакше
    відхилені пізніше EA угоди все одно з'їдали б денний бюджет."""
    trading_day = trading_day_from_bar_time(bar_time_raw)
    store.add_daily_risk(symbol, trading_day, risk_pct)


def record_trade_result(
    store: StateStore, symbol: str, result: str,
    trading_day: Optional[str] = None, config: Optional[AppConfig] = None,
) -> int:
    """Обгортка над store.record_trade_result (точка виклику 11.8). Якщо попередній стоп
    (>= max_consecutive_losses) належить ВЧОРАШНЬОМУ або ранішому дню — серія починається заново,
    інакше після стопу лічильник ніколи б не скидався (нових угод немає, виграш неможливий)."""
    if trading_day and config is not None and result == "loss":
        count, last_day = store.get_loss_streak(symbol)
        max_losses = config.get("money_management", "max_consecutive_losses")
        if count >= max_losses and last_day is not None and trading_day > last_day:
            store.reset_consecutive_losses(symbol)
    return store.record_trade_result(symbol, result, trading_day)
