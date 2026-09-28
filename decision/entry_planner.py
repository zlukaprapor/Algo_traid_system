"""
Модуль 5 — decision/entry_planner.py

11.5: P_entry = L (ціна рівня сигналу), TP = найближчий протилежний
H1-рівень L_opp У НАПРЯМКУ УГОДИ. "Протилежний" [Інженерне рішення,
ТЗ не деталізує термін] — рівень ІНШОГО типу (якщо сигнал стався на
resistance, шукаємо найближчий support-рівень далі по ходу угоди, і
навпаки): при відбої/хибному пробої від resistance ціна йде вниз до
найближчого support знизу; при пробої resistance ціна йде вгору, і
метою стає найближчий support-рівень, розташований ВИЩЕ поточної ціни
(історична зона, що зараз опинилась попереду за ходом руху) — так само
дзеркально для support. Це узгоджується з ідеєю "дзеркального рівня"
(11.1.3, w5): рівні одного типу по обидва боки ціни рідше є природною
метою, ніж наступна зона протилежного типу.

Якщо найближчий L_opp не дає RR>=3 (для чого потрібен δ_SL з Модуля 6,
див. docstring там) — шукаємо наступний протилежний рівень далі; якщо
жоден не підходить — сигнал відхиляється (RR-фільтр, 11.7.4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.symbol_configs import AppConfig
from decision.stop_engine import check_rr
from signals.pattern_classifier import ActiveLevel
from utils.pipeline_log import Check, PipelineLogger


@dataclass(frozen=True)
class EntryPlan:
    entry_price: float
    take_profit: Optional[float]
    opposite_level: Optional[ActiveLevel]
    rr: float
    accepted: bool
    reason: str
    levels_tried: int
    rr_first_candidate: float = 0.0   # RR до НАЙБЛИЖЧОГО протилежного рівня (для логу, п. 6.1)


def _opposite_type(level_type: str) -> str:
    return "support" if level_type == "resistance" else "resistance"


def plan_entry_and_take_profit(
    level_price: float, level_type: str, direction: int, active_levels: list[ActiveLevel],
    delta_sl: float, config: AppConfig, symbol: str,
) -> EntryPlan:
    """P_entry = level_price (11.5). Перебирає протилежні рівні за
    зростанням відстані в напрямку угоди, повертає перший, що дає
    RR >= rr_min; якщо жоден не підходить — accepted=False."""
    entry_price = level_price
    opp_type = _opposite_type(level_type)

    candidates = [
        lv for lv in active_levels
        if lv.level_type == opp_type and (
            (direction > 0 and lv.price > entry_price) or (direction < 0 and lv.price < entry_price)
        )
    ]
    candidates.sort(key=lambda lv: abs(lv.price - entry_price))

    if not candidates:
        return EntryPlan(
            entry_price=entry_price, take_profit=None, opposite_level=None,
            rr=0.0, accepted=False, reason="no_opposite_level_in_trade_direction", levels_tried=0,
            rr_first_candidate=0.0,
        )

    rr_first = 0.0
    for i, lv in enumerate(candidates):
        rr, ok = check_rr(entry_price, lv.price, delta_sl, config, symbol)
        if i == 0:
            rr_first = rr
        if ok:
            return EntryPlan(
                entry_price=entry_price, take_profit=lv.price, opposite_level=lv,
                rr=rr, accepted=True, reason="rr_ok", levels_tried=i + 1,
                rr_first_candidate=rr_first,
            )

    last_rr, _ = check_rr(entry_price, candidates[-1].price, delta_sl, config, symbol)
    return EntryPlan(
        entry_price=entry_price, take_profit=None, opposite_level=None,
        rr=last_rr, accepted=False, reason="no_level_satisfies_rr_min", levels_tried=len(candidates),
        rr_first_candidate=rr_first,
    )


def plan_entry_and_log(
    level_price: float, level_type: str, direction: int, active_levels: list[ActiveLevel],
    delta_sl: float, config: AppConfig, symbol: str, bar_time: str,
    logger: Optional[PipelineLogger] = None,
) -> EntryPlan:
    """plan_entry_and_take_profit() + рівно ОДИН запис Модуля 5 у pipeline_*.jsonl
    (п. 6.1) незалежно від результату — навіть коли протилежного рівня немає."""
    plan = plan_entry_and_take_profit(level_price, level_type, direction, active_levels, delta_sl, config, symbol)
    if logger:
        rr_min = config.risk_param(symbol, "rr_min")
        found = plan.reason != "no_opposite_level_in_trade_direction"
        logger.log(
            symbol=symbol, tf="M15", bar_time=bar_time, module=5, module_name="entry_planner",
            checks=[
                Check("tp_level_found", found, "opposite-type level ahead in trade direction", found),
                Check("rr_at_first_candidate", plan.rr_first_candidate, f">= {rr_min}",
                      plan.rr_first_candidate >= rr_min),
                Check("tp_iteration_count", plan.levels_tried, ">= 1 (levels tried until RR ok)",
                      plan.levels_tried >= 1 and plan.accepted),
            ],
            result="passed" if plan.accepted else "rejected",
            reason=None if plan.accepted else plan.reason,
            next_module=6 if plan.accepted else None,
            extra={"entry_price": plan.entry_price, "take_profit": plan.take_profit, "rr": plan.rr},
        )
    return plan

