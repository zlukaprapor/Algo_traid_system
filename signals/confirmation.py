"""
Модуль 4 — signals/confirmation.py

Підтвердження кандидата сигналу (з Модуля 3) імпульсним рухом ціни
протягом вікна w барів M15 (11.4).

ADR (середньоденна зміна ціни) не має точної формули в ТЗ ("рахується
на D1/агрегатах з H1") — тут [Інженерне рішення]: агрегуємо H1-бари в
денні діапазони (max(High) - min(Low) за календарний день у часі
брокера) і беремо середнє за останні `adr_period_days` ПОВНИХ днів
СТРОГО до моменту сигналу (без lookahead). Період — не заданий явно в
ТЗ, підлягає каліброванню (п. 13.2), як і k_imp.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from typing import Optional

from config.symbol_configs import AppConfig
from levels.level_engine import AVG_BAR_SIZE_WINDOW, average_bar_size
from data.loader import Bar
from signals.pattern_classifier import PatternCandidate
from utils.pipeline_log import Check, PipelineLogger

# [Інженерне рішення] — період усереднення ADR, не заданий явно в ТЗ.
ADR_PERIOD_DAYS = 14


def compute_adr(h1_bars: list[Bar], reference_dt, period_days: int = ADR_PERIOD_DAYS) -> float:
    """Середній денний діапазон за `period_days` повних календарних днів
    строго до reference_dt (без бару, що містить сам reference_dt, і без
    lookahead у майбутнє)."""
    daily: "OrderedDict[date, list[float]]" = OrderedDict()
    for b in h1_bars:
        if b.bar_time_dt >= reference_dt:
            continue
        day = b.bar_time_dt.date()
        if day not in daily:
            daily[day] = [b.high, b.low]
        else:
            daily[day][0] = max(daily[day][0], b.high)
            daily[day][1] = min(daily[day][1], b.low)
    days_sorted = sorted(daily.keys())[-period_days:]
    if not days_sorted:
        return 0.0
    ranges = [daily[d][0] - daily[d][1] for d in days_sorted]
    return sum(ranges) / len(ranges)


@dataclass
class ConfirmationResult:
    status: str                 # "confirmed" | "weak_confirmation" | "pending"
    impulse_strength: float     # I / ADR
    reason: str


def confirm_signal(
    candidate: PatternCandidate, m15_bars: list[Bar], adr: float, config: AppConfig,
) -> ConfirmationResult:
    """11.4: I = |C_j - C_i|, j in [i+1, i+w]; confirmed якщо I >= k_imp*ADR
    для якогось j у вікні. Якщо вікно вже повністю пройшло і жоден бар не
    підтвердив — 'weak_confirmation' (не повне відхилення, п. 11.4)."""
    k_min = config.get("confirmation", "impulse_k_min")
    w = config.get("confirmation", "confirmation_window_bars")
    i = candidate.signal_index
    close_i = m15_bars[i].close

    # [Архітектурне рішення, Етап 6] Одиниця виміру імпульсу: "adr" — буквально п. 11.4
    # (I >= k*ADR; на реальному EURUSD k=2 => 0% підтверджень: ADR≈43 піпси, найсильніший імпульс за
    # 3 бари M15 ≈ 1.2 ADR), "avg_bar" — середній розмір M15-бара (як у критерії паранормального бару).
    unit = config.get("confirmation", "impulse_unit", default="adr")
    if unit == "avg_bar":
        denom = average_bar_size(m15_bars, i, AVG_BAR_SIZE_WINDOW)
        unavailable = "avg_bar_unavailable"
    else:
        denom = adr
        unavailable = "adr_unavailable"

    if denom <= 0:
        return ConfirmationResult(status="weak_confirmation", impulse_strength=0.0, reason=unavailable)

    window_end = i + w
    have_full_window = (window_end < len(m15_bars))
    last_available = min(window_end, len(m15_bars) - 1)

    best_impulse = 0.0
    for j in range(i + 1, last_available + 1):
        I = abs(m15_bars[j].close - close_i)
        best_impulse = max(best_impulse, I)
    impulse_strength = best_impulse / denom

    if impulse_strength >= k_min:
        return ConfirmationResult(status="confirmed", impulse_strength=impulse_strength, reason="impulse_threshold_met")

    if not have_full_window:
        return ConfirmationResult(status="pending", impulse_strength=impulse_strength, reason="window_not_closed_yet")

    return ConfirmationResult(status="weak_confirmation", impulse_strength=impulse_strength, reason="impulse_below_threshold")


def confirm_and_log(
    candidate: PatternCandidate, m15_bars: list[Bar], h1_bars: list[Bar], config: AppConfig,
    symbol: str, logger: Optional[PipelineLogger] = None, adr: Optional[float] = None,
) -> ConfirmationResult:
    reference_dt = m15_bars[candidate.signal_index].bar_time_dt
    if adr is None:
        adr = compute_adr(h1_bars, reference_dt)
    result = confirm_signal(candidate, m15_bars, adr, config)

    if logger:
        k_min = config.get("confirmation", "impulse_k_min")
        logger.log(
            symbol=symbol, tf="M15", bar_time=candidate.bar_time, module=4, module_name="confirmation",
            checks=[
                Check("adr", adr, "> 0", adr > 0),
                Check("impulse_strength", result.impulse_strength, f">= {k_min}", result.status == "confirmed"),
            ],
            result="passed" if result.status in ("confirmed", "weak_confirmation") else "skipped",
            reason=result.reason,
            next_module=5 if result.status == "confirmed" else None,
            extra={"confirmation_status": result.status, "signal_type": candidate.signal_type},
        )
    return result
