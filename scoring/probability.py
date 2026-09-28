"""
Модуль 8 — scoring/probability.py

Rule-based p̂ і τ (11.10), без ML:
    p̂ = f(σ(L), impulse_strength, approach_bias, signal_type, RR)
    τ  = 1/(1+σ(L))

f — не деталізована в ТЗ формула, лише перелік входів і те, що ваги
живуть у `scoring.weights` та каліброваться на бектесті (п. 13).
[Інженерне рішення] тут: f — зважена сума ЧОТИРЬОХ нормалізованих у
[0,1] компонент (ваги з конфігу в сумі дають 1.0, тому p̂ теж лишається
в [0,1]):
  - level_strength   -> σ(L) / level_strength_norm_cap, обрізано до 1
  - impulse_strength -> impulse_strength / confirmation.impulse_k_strong,
                         обрізано до 1 (перевикористання вже наявної
                         константи "сильного" імпульсу, а не нова)
  - approach_bias    -> `signal_type` тут і входить у гру: рахуємо,
                         чи approach_bias ("що очікувалось перед
                         дотиком", 11.2) УЗГОДЖУЄТЬСЯ з тим, що
                         фактично сталося (сигнал breakout-родини чи
                         reversal-родини, 11.3.6). Узгоджено -> 1.0,
                         суперечить -> 0.0, neutral -> 0.5. Це і є
                         внесок signal_type у f — окремої ваги під
                         нього в конфізі немає, він модулює саме цю
                         компоненту.
  - rr_bonus         -> наскільки RR перевищує мінімум (rr_min..rr_norm_cap),
                         обрізано до 1
"""
from __future__ import annotations

from dataclasses import dataclass

from config.symbol_configs import AppConfig
from signals.pattern_classifier import ApproachBias, SignalType

REVERSAL_SIGNAL_TYPES = {"rebound", "false_breakout_1bar", "false_breakout_2bar", "false_breakout_nbar"}


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def normalize_level_strength(level_strength: float, config: AppConfig) -> float:
    cap = config.get("scoring", "level_strength_norm_cap")
    if cap <= 0:
        return 0.0
    return _clip01(level_strength / cap)


def normalize_impulse_strength(impulse_strength: float, config: AppConfig) -> float:
    cap = config.get("confirmation", "impulse_k_strong")
    if cap <= 0:
        return 0.0
    return _clip01(impulse_strength / cap)


def approach_alignment(approach_bias: ApproachBias, signal_type: SignalType) -> float:
    """Чи узгоджується прогноз підходу (11.2) з фактичним сигналом (11.3)."""
    if approach_bias == "neutral":
        return 0.5
    is_reversal = signal_type in REVERSAL_SIGNAL_TYPES
    if is_reversal:
        return 1.0 if approach_bias == "rebound_likely" else 0.0
    return 1.0 if approach_bias == "breakout_likely" else 0.0


def normalize_rr(rr: float, config: AppConfig, symbol: str) -> float:
    rr_min = config.risk_param(symbol, "rr_min")
    cap = config.get("scoring", "rr_norm_cap")
    if cap <= rr_min:
        return 1.0
    return _clip01((rr - rr_min) / (cap - rr_min))


@dataclass(frozen=True)
class ProbabilityResult:
    ml_probability: float
    tau: float
    components: dict[str, float]   # для логування в pipeline_*.jsonl (п. 6.1)


def compute_probability(
    level_strength: float, impulse_strength: float, approach_bias: ApproachBias,
    signal_type: SignalType, rr: float, config: AppConfig, symbol: str,
) -> ProbabilityResult:
    w = config.get("scoring", "weights")
    c_level = normalize_level_strength(level_strength, config)
    c_impulse = normalize_impulse_strength(impulse_strength, config)
    c_approach = approach_alignment(approach_bias, signal_type)
    c_rr = normalize_rr(rr, config, symbol)

    p = (
        w["level_strength"] * c_level
        + w["impulse_strength"] * c_impulse
        + w["approach_bias"] * c_approach
        + w["rr_bonus"] * c_rr
    )
    tau = 1.0 / (1.0 + level_strength)

    return ProbabilityResult(
        ml_probability=_clip01(p),
        tau=tau,
        components={
            "level_strength": c_level, "impulse_strength": c_impulse,
            "approach_bias": c_approach, "rr_bonus": c_rr,
        },
    )
