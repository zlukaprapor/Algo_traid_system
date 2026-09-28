"""
Модуль 6 — decision/stop_engine.py

Розрахунок stop_loss (11.7) + ATR-фільтр "запасу ходу" (11.6). Не
залежить від take_profit — тому обчислюється НЕЗАЛЕЖНО від Модуля 5
(entry_planner), хоча в таблиці модулів іде під номером 6: entry_planner
(Модуль 5) сам викликає compute_stop() звідси, щоб мати δ_SL для пошуку
TP-рівня з достатнім RR (11.5 — "якщо RR<3 для найближчого L_opp, шукати
далі"). Порядок викликів у пайплайні: entry(=L) -> stop -> TP-пошук
(RR-залежний) -> RR-фільтр (11.7.4).

k_sl (11.7.1) заданий у ТЗ як ДІАПАЗОН [0.001, 0.002] (risk.sl_calc_pct_min/max),
не єдине число. [Інженерне рішення]: беремо середину діапазону як
робоче значення; підлягає каліброванню (п. 13.2), як і `sl_tech_offset_points`
(буфер технічного стопа за рівнем, ТЗ дає діапазон 1-2 пункти, у конфізі —
середина 1.5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from config.symbol_configs import AppConfig
from data.loader import Bar
from utils.pipeline_log import Check, PipelineLogger


@dataclass(frozen=True)
class StopResult:
    sl: float
    delta_sl: float
    source: Literal["technical", "calculated"]
    delta_calc: float
    delta_tech: float


def compute_calc_stop(entry_price: float, config: AppConfig, symbol: str) -> float:
    """11.7.1: δ_calc = k_sl * P_entry, k_sl з середини [sl_calc_pct_min, sl_calc_pct_max]."""
    k_min = config.risk_param(symbol, "sl_calc_pct_min")
    k_max = config.risk_param(symbol, "sl_calc_pct_max")
    k_sl = (k_min + k_max) / 2.0
    return k_sl * entry_price


def compute_technical_stop(
    entry_price: float, level_price: float, direction: int, config: AppConfig, symbol: str,
) -> tuple[float, float]:
    """11.7.2: SL_tech = L ∓ буфер (1-2 пункти, `risk.sl_tech_offset_points`),
    δ_tech = |P_entry - SL_tech|. Для long (d=+1) буфер знизу від рівня,
    для short (d=-1) — зверху."""
    sc = config.symbol(symbol)
    buffer_points = config.risk_param(symbol, "sl_tech_offset_points")
    buffer_price = sc.price_delta(buffer_points)
    sl_tech = level_price - direction * buffer_price
    delta_tech = abs(entry_price - sl_tech)
    return sl_tech, delta_tech


def select_final_stop(
    entry_price: float, direction: int, delta_tech: float, delta_calc: float, config: AppConfig, symbol: str,
) -> StopResult:
    """11.7.3: δ_SL = δ_tech, якщо δ_tech <= 1.2*δ_calc, інакше δ_calc."""
    max_over_calc = config.risk_param(symbol, "sl_tech_max_over_calc")
    if delta_tech <= max_over_calc * delta_calc:
        delta_sl = delta_tech
        source = "technical"
    else:
        delta_sl = delta_calc
        source = "calculated"
    sl = entry_price - direction * delta_sl
    return StopResult(sl=sl, delta_sl=delta_sl, source=source, delta_calc=delta_calc, delta_tech=delta_tech)


def compute_stop(
    entry_price: float, level_price: float, direction: int, config: AppConfig, symbol: str,
) -> StopResult:
    """Зручна обгортка: рахує δ_calc, δ_tech і фінальний SL одним викликом."""
    delta_calc = compute_calc_stop(entry_price, config, symbol)
    _, delta_tech = compute_technical_stop(entry_price, level_price, direction, config, symbol)
    return select_final_stop(entry_price, direction, delta_tech, delta_calc, config, symbol)


def check_rr(entry_price: float, take_profit: float, delta_sl: float, config: AppConfig, symbol: str) -> tuple[float, bool]:
    """11.7.4: RR = |TP-P_entry|/δ_SL; accept ⟺ RR >= rr_min."""
    if delta_sl <= 0:
        return 0.0, False
    rr_min = config.risk_param(symbol, "rr_min")
    rr = abs(take_profit - entry_price) / delta_sl
    return rr, rr >= rr_min


def check_atr_suitability(atr_daily: float, delta_sl: float, config: AppConfig, symbol: str) -> bool:
    """11.6, друга частина: торгувати інструмент лише якщо ATR_daily >= 5*δ_SL
    (atr_to_stop_min_ratio)."""
    min_ratio = config.risk_param(symbol, "atr_to_stop_min_ratio")
    if delta_sl <= 0:
        return False
    return atr_daily >= min_ratio * delta_sl


def compute_gas_left(close_price: float, open_of_day: float, atr_daily: float) -> float:
    """11.6: gas_left = 1 - |C_i - Open_day| / ATR_daily."""
    if atr_daily <= 0:
        return 0.0
    moved_today = abs(close_price - open_of_day)
    return 1.0 - moved_today / atr_daily


def check_gas_tank(
    close_price: float, open_of_day: float, atr_daily: float, is_new_local_extreme: bool,
    config: AppConfig, symbol: str,
) -> tuple[float, bool]:
    """11.6: відхилити трендовий вхід, якщо gas_left < поріг AND ціна не на
    новому локальному екстремумі."""
    threshold = config.risk_param(symbol, "gas_tank_threshold")
    gas_left = compute_gas_left(close_price, open_of_day, atr_daily)
    ok = gas_left >= threshold or is_new_local_extreme
    return gas_left, ok


def is_new_local_extreme(bars: list[Bar], i: int, direction: int, config: AppConfig, symbol: str) -> bool:
    """Допоміжна ознака для 11.6 ("ціна не на новому локальному екстремумі")
    — не формалізована в ТЗ як формула. [Інженерне рішення]: бар i є новим
    локальним екстремумом, якщо його close — найвищий (long) / найнижчий
    (short) серед останніх `gas_tank_local_extreme_lookback_bars` барів
    включно з ним самим."""
    lookback = config.risk_param(symbol, "gas_tank_local_extreme_lookback_bars")
    start = max(0, i - lookback + 1)
    window = bars[start:i + 1]
    if not window:
        return False
    closes = [b.close for b in window]
    return bars[i].close >= max(closes) if direction > 0 else bars[i].close <= min(closes)


def log_stop_evaluation(
    logger: Optional[PipelineLogger], symbol: str, bar_time: str, entry_price: float,
    stop: StopResult, take_profit: Optional[float], atr_daily: float,
    gas_left: float, gas_ok: bool, gas_applicable: bool, config: AppConfig,
) -> tuple[float, bool]:
    """Рівно ОДИН запис Модуля 6 (п. 6.1) з усіма перевірками stop_engine:
    sl_calc, sl_tech, sl_tech_within_1_2x_calc, rr, rr_min_check (11.7.4 —
    рядок passed:false коли RR<3), atr_daily_min_ratio (11.6), gas_tank_ok.

    Викликається ПІСЛЯ entry_planner (TP потрібен для RR) — порядок у
    пайплайні: compute_stop -> plan_entry -> цей лог. Повертає (rr, rr_ok),
    щоб викликач не рахував RR вдруге. Якщо logger=None — лише повертає
    RR-результат, нічого не пише."""
    rr_min = config.risk_param(symbol, "rr_min")
    max_over = config.risk_param(symbol, "sl_tech_max_over_calc")
    min_ratio = config.risk_param(symbol, "atr_to_stop_min_ratio")

    if take_profit is not None:
        rr, rr_ok = check_rr(entry_price, take_profit, stop.delta_sl, config, symbol)
        rr_computable = stop.delta_sl > 0
    else:
        rr, rr_ok, rr_computable = 0.0, False, False

    atr_ok = check_atr_suitability(atr_daily, stop.delta_sl, config, symbol)
    tech_within = stop.delta_tech <= max_over * stop.delta_calc
    gas_check_passed = gas_ok or not gas_applicable

    if logger:
        checks = [
            Check("sl_calc", stop.delta_calc, "k_sl * P_entry (delta_calc)", stop.delta_calc > 0),
            Check("sl_tech", stop.delta_tech, "|P_entry - SL_tech| (delta_tech)", stop.delta_tech > 0),
            Check("sl_tech_within_1_2x_calc", tech_within, f"delta_tech <= {max_over} * delta_calc", tech_within),
            Check("rr", rr, "|TP - P_entry| / delta_SL", rr_computable),
            Check("rr_min_check", rr, f">= {rr_min}", rr_ok),
            Check("atr_daily_min_ratio", atr_daily / stop.delta_sl if stop.delta_sl > 0 else 0.0,
                  f">= {min_ratio}", atr_ok),
            Check("gas_tank_ok", gas_ok,
                  "gas_left >= threshold OR new local extreme" + ("" if gas_applicable else " (n/a: non-breakout)"),
                  gas_check_passed),
        ]
        if not rr_ok:
            reason = "no_take_profit_level" if take_profit is None else "rr_below_min"
        elif not atr_ok:
            reason = "atr_daily_below_min_ratio"
        elif not gas_check_passed:
            reason = "gas_tank_exhausted"
        else:
            reason = None
        passed = reason is None
        logger.log(
            symbol=symbol, tf="M15", bar_time=bar_time, module=6, module_name="stop_engine",
            checks=checks, result="passed" if passed else "rejected", reason=reason,
            next_module=7 if passed else None,
            extra={"sl": stop.sl, "delta_sl": stop.delta_sl, "sl_source": stop.source, "gas_left": gas_left},
        )
    return rr, rr_ok

