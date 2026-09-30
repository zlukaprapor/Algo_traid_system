"""
Етап 4 — backtest/calibrate.py [Архітектурне рішення] (п. 13.2)

Walk-forward калібрування двох наборів ваг:
  * `levels.strength_weights` (Модуль 2, σ(L))   — змінюють набір угод (tie-break, пруннінг рівнів)
  * `scoring.weights`         (Модуль 8, p̂)       — змінюють лише p̂

================ Важливе спостереження про мету оптимізації ================
[Інженерне рішення] `ml_probability` і `tau` в поточній системі НІДЕ не є
гейтом: `execution/decision_engine.py` їх не читає, EA лише отримує в
`_order.csv`. Отже PnL бектесту від `scoring.weights` не залежить взагалі, і
"максимізувати PnL по scoring.weights" було б порожньою операцією. Тому:
  * `strength_weights` -> метрика `calibration.objective` (expectancy / total_r /
    sharpe) на повному наборі угод, бектест перезапускається для кожного кандидата;
  * `scoring.weights`  -> expectancy ТОП-частки угод за p̂ (`scoring_keep_fraction`) —
    "якби p̂ використовувався як фільтр, наскільки кращі відібрані угоди".
    Це дешево: компоненти p̂ зберігаються в `ClosedTrade`, бектест не повторюється.

================================ Схема ====================================
1. `make_folds()` — ковзні пари (тренування -> наступний відрізок поза вибіркою).
2. Для кожного фолда: `fit_window()` на тренуванні, потім оцінка "старі vs нові
   ваги" на відрізку поза вибіркою (Модуль 2 будується з H1-історії ДО початку
   вікна — без lookahead).
3. Прийняття: нові ваги приймаються лише якщо об'єднана метрика поза вибіркою
   покращилась (`require_oos_improvement`). Окремо для strength і scoring.
4. Фінальне підгонювання — на найсвіжішому тренувальному вікні (`fit_window` ще раз).
5. Кожен запуск створює НОВУ `config_version` (п. 15), навіть якщо ваги лишились
   старими (у note видно чому); старий settings.yaml архівується у
   `config/versions/`.

Запуск:
    python -m backtest.calibrate --symbol EURUSD
    python -m backtest.calibrate                      # усі символи з конфіга (ваги глобальні!)
    python -m backtest.calibrate --check-staleness    # лише прапорець застарілості
    python -m backtest.calibrate --check-due          # чи настав каденс перекалібрування

Ваги в конфізі ГЛОБАЛЬНІ, а не по символах: калібрування на одному символі
застосовується до всіх — CLI про це попереджає.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import yaml

from backtest.engine import ClosedTrade, run_backtest
from config.symbol_configs import DEFAULT_CONFIG_PATH, AppConfig
from data.loader import Bar, csv_filename, load_csv
from scoring.probability import compute_probability
from state.store import StateStore

log = logging.getLogger("gerchik.calibrate")

SCORING_KEYS = ("level_strength", "impulse_strength", "approach_bias", "rr_bonus")
STRENGTH_KEYS = ("touches", "false_breakouts", "paranormal", "historical", "mirror")
ANCHOR_STRENGTH_KEY = "touches"

FLAG_RECALIBRATION_NEEDED = "recalibration_needed"      # runtime_flags: "1" | "0"
FLAG_RECALIBRATION_REASON = "recalibration_reason"
FLAG_LAST_CALIBRATION_AT = "last_calibration_at"        # UTC ISO

_EPS = 1e-12

BacktestFn = Callable[[str, list, list, AppConfig], list]   # (symbol, h1, m15, config) -> list[ClosedTrade]


# ============================================================================
# Параметри
# ============================================================================

@dataclass(frozen=True)
class CalibrationSettings:
    cadence_days: int = 30
    cadence_trades: int = 50
    staleness_expectancy_min: float = 0.0
    staleness_window_trades: int = 30
    train_days: int = 365
    test_days: int = 90
    step_days: int = 90
    warmup_days: int = 730
    objective: str = "expectancy"
    min_train_trades: int = 20
    min_oos_trades: int = 10
    scoring_keep_fraction: float = 0.5
    scoring_grid_step: float = 0.1
    max_coordinate_passes: int = 2
    max_strength_evals: int = 40
    require_oos_improvement: bool = True
    strength_grid: dict = field(default_factory=lambda: {
        "false_breakouts": [0.5, 1.0, 1.5, 2.0, 3.0],
        "paranormal": [0.0, 0.5, 1.0, 2.0],
        "historical": [0.0, 0.5, 1.0],
        "mirror": [0.0, 0.5, 1.0],
    })

    @classmethod
    def from_config(cls, config: AppConfig, **overrides) -> "CalibrationSettings":
        raw = dict(config.get("calibration", default={}) or {})
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"settings.yaml calibration: невідомі ключі {sorted(unknown)}")
        s = cls(**raw)
        if s.objective not in ("expectancy", "total_r", "sharpe"):
            raise ValueError(f"calibration.objective='{s.objective}': очікується expectancy|total_r|sharpe")
        if not 0 < s.scoring_keep_fraction <= 1:
            raise ValueError("calibration.scoring_keep_fraction має бути в (0, 1]")
        if min(s.train_days, s.test_days, s.step_days) <= 0:
            raise ValueError("calibration.train_days/test_days/step_days мають бути > 0")
        return s


# ============================================================================
# Метрики
# ============================================================================

def expectancy(pnls: Sequence[float]) -> float:
    return sum(pnls) / len(pnls) if pnls else 0.0


def sharpe(pnls: Sequence[float]) -> float:
    """Sharpe на угоду (mean/std, ddof=1), без річної анулізації — угоди
    нерівномірні в часі, тому корисний лише для порівняння наборів між собою."""
    if len(pnls) < 2:
        return 0.0
    sd = statistics.stdev(pnls)
    return statistics.fmean(pnls) / sd if sd > _EPS else 0.0


def objective_value(trades: Sequence[ClosedTrade], name: str) -> float:
    pnls = [t.pnl_r for t in trades]
    if name == "expectancy":
        return expectancy(pnls)
    if name == "total_r":
        return sum(pnls)
    if name == "sharpe":
        return sharpe(pnls)
    raise ValueError(f"невідома мета: {name}")


def top_fraction_expectancy(pnls: Sequence[float], scores: Sequence[float], keep_fraction: float) -> Optional[float]:
    """Середній pnl_r угод з найвищим p̂ (топ `keep_fraction`, щонайменше 1).
    При однакових p̂ порядок хронологічний (стабільне сортування)."""
    n = len(pnls)
    if n == 0:
        return None
    k = max(1, math.ceil(keep_fraction * n))
    order = sorted(range(n), key=lambda i: -scores[i])
    return statistics.fmean(pnls[i] for i in order[:k])


# ============================================================================
# Вікна walk-forward
# ============================================================================

@dataclass(frozen=True)
class Fold:
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime


def make_folds(first: datetime, last: datetime, train_days: int, test_days: int, step_days: int) -> list[Fold]:
    """Ковзні (тренування, тест) без перетину тестових відрізків і з тестом
    строго ПІСЛЯ тренування. Неповний хвіст історії відкидається — його
    покриває фінальне підгонювання на найсвіжішому вікні."""
    folds: list[Fold] = []
    start = first
    while True:
        train_end = start + timedelta(days=train_days)
        test_end = train_end + timedelta(days=test_days)
        if test_end > last:
            break
        folds.append(Fold(start, train_end, train_end, test_end))
        start += timedelta(days=step_days)
    return folds


def slice_bars(h1: Sequence[Bar], m15: Sequence[Bar], start: datetime, end: datetime, warmup_days: int) -> tuple[list, list]:
    """M15 — рівно [start, end). H1 — [start - warmup, end): історія ДО вікна
    йде на побудову рівнів, ніщо після `end` не потрапляє."""
    warm = start - timedelta(days=warmup_days)
    return (
        [b for b in h1 if warm <= b.bar_time_dt < end],
        [b for b in m15 if start <= b.bar_time_dt < end],
    )


def default_backtest_fn(symbol: str, h1: list, m15: list, config: AppConfig) -> list:
    """Один ізольований бектест на тимчасовій SQLite (жодного Singleton, живий
    state/gerchik_state.db не чіпається)."""
    with tempfile.TemporaryDirectory(prefix="gerchik_cal_") as d:
        store = StateStore(Path(d) / "cal.db")
        try:
            return run_backtest(symbol, h1, m15, config, store, logger=None).trades
        finally:
            store.close()


# ============================================================================
# Пошук ваг
# ============================================================================

def simplex_grid(keys: Sequence[str], step: float) -> list[dict[str, float]]:
    """Усі ваги з кроком `step`, що в сумі дають рівно 1.0."""
    n = round(1.0 / step)
    if abs(n * step - 1.0) > 1e-9:
        raise ValueError(f"scoring_grid_step={step}: 1/step має бути цілим")
    out: list[dict[str, float]] = []

    def rec(i: int, left: int, acc: list[int]) -> None:
        if i == len(keys) - 1:
            parts = acc + [left]
            out.append({k: round(v / n, 6) for k, v in zip(keys, parts)})
            return
        for v in range(left + 1):
            rec(i + 1, left - v, acc + [v])

    rec(0, n, [])
    return out


def _l1(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(abs(a[k] - b[k]) for k in a)


def scoring_components(trades: Sequence[ClosedTrade], config: AppConfig) -> list[dict[str, float]]:
    """Компоненти p̂ (не залежать від scoring.weights) — рахуються один раз."""
    return [
        compute_probability(
            t.level_strength, t.impulse_strength, t.approach_bias, t.signal_type, t.rr_planned, config, t.symbol,
        ).components
        for t in trades
    ]


def score_with(weights: dict[str, float], comps: Sequence[dict[str, float]]) -> list[float]:
    return [sum(weights[k] * c[k] for k in SCORING_KEYS) for c in comps]


def fit_scoring_weights(
    trades: Sequence[ClosedTrade], config: AppConfig, current: dict[str, float], cs: CalibrationSettings,
) -> tuple[dict[str, float], Optional[float], str]:
    """Повний перебір сітки на симплексі. Повертає (ваги, метрика, примітка).
    При рівності метрик перемагає набір, найближчий до поточного (консервативно)."""
    if len(trades) < cs.min_train_trades:
        return dict(current), None, f"skip: {len(trades)} угод < min_train_trades={cs.min_train_trades}"
    comps = scoring_components(trades, config)
    pnls = [t.pnl_r for t in trades]
    best_w, best_key, best_val = dict(current), None, None
    for w in simplex_grid(SCORING_KEYS, cs.scoring_grid_step) + [dict(current)]:
        val = top_fraction_expectancy(pnls, score_with(w, comps), cs.scoring_keep_fraction)
        key = (-round(val, 10), _l1(w, current))
        if best_key is None or key < best_key:
            best_w, best_key, best_val = dict(w), key, val
    return best_w, best_val, "ok"


def optimize_strength_weights(
    eval_fn: Callable[[dict[str, float]], Optional[float]],
    start: dict[str, float], grid: dict[str, Sequence[float]], max_passes: int, max_evals: int,
) -> tuple[dict[str, float], Optional[float], int]:
    """Покоординатний пошук: для кожної ваги з `grid` перебираємо кандидатів
    при інших зафіксованих, беремо найкращого (при рівності лишаємо поточне).
    `eval_fn` повертає метрику або None (замало угод). Кількість викликів
    обмежена `max_evals` — кожен виклик = повний бектест."""
    cache: dict[tuple, Optional[float]] = {}
    evals = 0

    def ev(w: dict[str, float]) -> float:
        nonlocal evals
        key = tuple(round(w[k], 6) for k in STRENGTH_KEYS)
        if key not in cache:
            if evals >= max_evals:
                return -math.inf
            evals += 1
            cache[key] = eval_fn(w)
        v = cache[key]
        return -math.inf if v is None else v

    current = dict(start)
    current_val = ev(current)
    if current_val == -math.inf:
        return current, None, evals          # замало угод навіть на поточних вагах — оптимізувати нічого

    for _ in range(max_passes):
        improved = False
        for k, candidates in grid.items():
            for v in candidates:
                if abs(v - current[k]) < _EPS:
                    continue
                trial = {**current, k: float(v)}
                val = ev(trial)
                if val > current_val + _EPS:
                    current, current_val, improved = trial, val, True
        if not improved or evals >= max_evals:
            break
    return current, current_val, evals


# ============================================================================
# Фіт вікна і walk-forward
# ============================================================================

SymbolData = dict[str, tuple[list, list]]   # symbol -> (h1_bars, m15_bars)


def run_window(
    data: SymbolData, start: datetime, end: datetime, config: AppConfig, cs: CalibrationSettings,
    backtest_fn: BacktestFn,
) -> list[ClosedTrade]:
    trades: list[ClosedTrade] = []
    for symbol, (h1, m15) in data.items():
        h1s, m15s = slice_bars(h1, m15, start, end, cs.warmup_days)
        if not m15s:
            continue
        trades.extend(backtest_fn(symbol, h1s, m15s, config))
    trades.sort(key=lambda t: t.entry_bar_time)
    return trades


@dataclass
class FitResult:
    strength_weights: dict[str, float]
    scoring_weights: dict[str, float]
    train_trades_old: int
    train_trades_new: int
    train_objective_old: Optional[float]
    train_objective_new: Optional[float]
    train_ranking_old: Optional[float]
    train_ranking_new: Optional[float]
    strength_evals: int
    notes: list[str] = field(default_factory=list)


def fit_window(
    data: SymbolData, start: datetime, end: datetime, config: AppConfig, cs: CalibrationSettings,
    backtest_fn: BacktestFn,
) -> FitResult:
    """Підбір обох наборів ваг на [start, end)."""
    cur_strength = {k: float(config.get("levels", "strength_weights")[k]) for k in STRENGTH_KEYS}
    cur_scoring = {k: float(config.get("scoring", "weights")[k]) for k in SCORING_KEYS}
    notes: list[str] = []

    def cfg_with(strength: dict[str, float]) -> AppConfig:
        return config.with_overrides({("levels", "strength_weights"): strength})

    def eval_strength(w: dict[str, float]) -> Optional[float]:
        trades = run_window(data, start, end, cfg_with(w), cs, backtest_fn)
        return objective_value(trades, cs.objective) if len(trades) >= cs.min_train_trades else None

    grid = {k: v for k, v in cs.strength_grid.items() if k != ANCHOR_STRENGTH_KEY}
    best_strength, best_obj, n_evals = optimize_strength_weights(
        eval_strength, cur_strength, grid, cs.max_coordinate_passes, cs.max_strength_evals,
    )
    if best_obj is None:
        notes.append(f"strength: замало угод (<{cs.min_train_trades}) — ваги σ(L) не змінено")

    trades_old = run_window(data, start, end, cfg_with(cur_strength), cs, backtest_fn)
    trades_new = trades_old if best_strength == cur_strength else run_window(data, start, end, cfg_with(best_strength), cs, backtest_fn)
    obj_old = objective_value(trades_old, cs.objective) if trades_old else None
    obj_new = objective_value(trades_new, cs.objective) if trades_new else None

    cfg_new = cfg_with(best_strength)
    best_scoring, rank_new, snote = fit_scoring_weights(trades_new, cfg_new, cur_scoring, cs)
    if snote != "ok":
        notes.append(f"scoring: {snote}")
    rank_old = None
    if trades_new:
        rank_old = top_fraction_expectancy(
            [t.pnl_r for t in trades_new], score_with(cur_scoring, scoring_components(trades_new, cfg_new)),
            cs.scoring_keep_fraction,
        )
    return FitResult(
        strength_weights=best_strength, scoring_weights=best_scoring,
        train_trades_old=len(trades_old), train_trades_new=len(trades_new),
        train_objective_old=obj_old, train_objective_new=obj_new,
        train_ranking_old=rank_old, train_ranking_new=rank_new,
        strength_evals=n_evals, notes=notes,
    )


@dataclass
class FoldResult:
    fold: Fold
    fit: FitResult
    trades_old: list[ClosedTrade]
    trades_new: list[ClosedTrade]


@dataclass
class CalibrationOutcome:
    old_strength: dict[str, float]
    old_scoring: dict[str, float]
    fitted_strength: dict[str, float]
    fitted_scoring: dict[str, float]
    adopted_strength: dict[str, float]
    adopted_scoring: dict[str, float]
    strength_adopted: bool
    scoring_adopted: bool
    folds: list[FoldResult]
    final_fit: FitResult
    oos: dict[str, Optional[float]]
    notes: list[str]

    @property
    def changed(self) -> bool:
        return self.strength_adopted or self.scoring_adopted


def memoize_backtest(backtest_fn: BacktestFn) -> BacktestFn:
    """Кеш бектестів у межах одного калібрування: те саме вікно з тими самими
    `strength_weights` не рахується двічі (fit_window повторно проганяє
    вже оцінені під час пошуку конфігурації). Бектест — найдорожча частина."""
    cache: dict[tuple, list] = {}

    def wrapped(symbol: str, h1: list, m15: list, config: AppConfig) -> list:
        w = config.get("levels", "strength_weights")
        key = (
            symbol, len(m15), m15[0].bar_time_raw if m15 else "", m15[-1].bar_time_raw if m15 else "",
            h1[0].bar_time_raw if h1 else "", tuple(round(float(w[k]), 6) for k in STRENGTH_KEYS),
        )
        if key not in cache:
            cache[key] = backtest_fn(symbol, h1, m15, config)
        return cache[key]

    return wrapped


def run_walk_forward(
    data: SymbolData, config: AppConfig, cs: CalibrationSettings, backtest_fn: BacktestFn = default_backtest_fn,
) -> CalibrationOutcome:
    backtest_fn = memoize_backtest(backtest_fn)
    all_m15 = [b for _, (_, m15) in data.items() for b in m15]
    if not all_m15:
        raise ValueError("Немає M15-барів для калібрування")
    first = min(b.bar_time_dt for b in all_m15)
    last = max(b.bar_time_dt for b in all_m15)

    old_strength = {k: float(config.get("levels", "strength_weights")[k]) for k in STRENGTH_KEYS}
    old_scoring = {k: float(config.get("scoring", "weights")[k]) for k in SCORING_KEYS}
    notes: list[str] = []

    # --- walk-forward: підгонка на тренуванні -> оцінка старих/нових ваг поза вибіркою ---
    folds = make_folds(first, last, cs.train_days, cs.test_days, cs.step_days)
    fold_results: list[FoldResult] = []
    for i, f in enumerate(folds, 1):
        log.info("Фолд %d/%d: train %s..%s test ..%s", i, len(folds), f.train_start.date(), f.train_end.date(), f.test_end.date())
        fit = fit_window(data, f.train_start, f.train_end, config, cs, backtest_fn)
        old_trades = run_window(data, f.test_start, f.test_end, config, cs, backtest_fn)
        new_cfg = config.with_overrides({("levels", "strength_weights"): fit.strength_weights})
        new_trades = old_trades if fit.strength_weights == old_strength else run_window(data, f.test_start, f.test_end, new_cfg, cs, backtest_fn)
        fold_results.append(FoldResult(f, fit, old_trades, new_trades))

    # --- фінальне підгонювання на найсвіжішому вікні ---
    final_start = max(first, last - timedelta(days=cs.train_days))
    log.info("Фінальне підгонювання: %s..%s", final_start.date(), last.date())
    final_fit = fit_window(data, final_start, last + timedelta(seconds=1), config, cs, backtest_fn)

    # --- рішення про прийняття (лише за даними поза вибіркою) ---
    pooled_old = [t for fr in fold_results for t in fr.trades_old]
    pooled_new = [t for fr in fold_results for t in fr.trades_new]
    oos: dict[str, Optional[float]] = {
        "n_folds": float(len(fold_results)),
        "n_trades_old": float(len(pooled_old)), "n_trades_new": float(len(pooled_new)),
        "objective_old": objective_value(pooled_old, cs.objective) if pooled_old else None,
        "objective_new": objective_value(pooled_new, cs.objective) if pooled_new else None,
        "win_rate_old": _win_rate(pooled_old), "win_rate_new": _win_rate(pooled_new),
        "ranking_old": None, "ranking_new": None,
    }

    strength_changed = final_fit.strength_weights != old_strength
    scoring_changed = final_fit.scoring_weights != old_scoring

    def enough_evidence() -> bool:
        return (len(pooled_old) >= cs.min_oos_trades and len(pooled_new) >= cs.min_oos_trades
                and oos["objective_old"] is not None and oos["objective_new"] is not None)

    if not cs.require_oos_improvement:
        strength_adopted = strength_changed
    elif not strength_changed:
        strength_adopted = False
    elif not fold_results:
        strength_adopted = False
        notes.append("strength: немає жодного фолда (замало історії) — доказів поза вибіркою нема, ваги σ(L) не змінено")
    elif not enough_evidence():
        strength_adopted = False
        notes.append(f"strength: поза вибіркою < {cs.min_oos_trades} угод — доказів покращення нема, ваги σ(L) не змінено")
    else:
        strength_adopted = oos["objective_new"] > oos["objective_old"] + _EPS
        if not strength_adopted:
            notes.append("strength: покращення поза вибіркою немає — ваги σ(L) не змінено")

    adopted_strength = dict(final_fit.strength_weights) if strength_adopted else dict(old_strength)

    # scoring оцінюється на тому наборі угод, що реально діятиме після рішення про strength
    chosen_trades = pooled_new if strength_adopted else pooled_old
    chosen_cfg = config.with_overrides({("levels", "strength_weights"): adopted_strength})
    if chosen_trades:
        comps = scoring_components(chosen_trades, chosen_cfg)
        pnls = [t.pnl_r for t in chosen_trades]
        oos["ranking_old"] = top_fraction_expectancy(pnls, score_with(old_scoring, comps), cs.scoring_keep_fraction)
        oos["ranking_new"] = top_fraction_expectancy(pnls, score_with(final_fit.scoring_weights, comps), cs.scoring_keep_fraction)

    if not cs.require_oos_improvement:
        scoring_adopted = scoring_changed
    elif not scoring_changed:
        scoring_adopted = False
    elif not fold_results or len(chosen_trades) < cs.min_oos_trades:
        scoring_adopted = False
        notes.append("scoring: замало даних поза вибіркою — ваги p̂ не змінено")
    else:
        scoring_adopted = oos["ranking_new"] > oos["ranking_old"] + _EPS
        if not scoring_adopted:
            notes.append("scoring: покращення поза вибіркою немає — ваги p̂ не змінено")
    adopted_scoring = dict(final_fit.scoring_weights) if scoring_adopted else dict(old_scoring)

    notes.extend(final_fit.notes)
    return CalibrationOutcome(
        old_strength=old_strength, old_scoring=old_scoring,
        fitted_strength=dict(final_fit.strength_weights), fitted_scoring=dict(final_fit.scoring_weights),
        adopted_strength=adopted_strength, adopted_scoring=adopted_scoring,
        strength_adopted=strength_adopted, scoring_adopted=scoring_adopted,
        folds=fold_results, final_fit=final_fit, oos=oos, notes=notes,
    )


def _win_rate(trades: Sequence[ClosedTrade]) -> Optional[float]:
    closed = [t for t in trades if t.pnl_r != 0]
    return (sum(1 for t in closed if t.pnl_r > 0) / len(closed)) if closed else None


# ============================================================================
# Критерій застарілості (п. 13.2) і каданс
# ============================================================================

@dataclass(frozen=True)
class StalenessResult:
    stale: bool
    n_trades: int
    expectancy: Optional[float]
    sharpe: Optional[float]
    threshold: float
    reason: str


def evaluate_staleness(pnl_r: Sequence[float], window: int, min_expectancy: float) -> StalenessResult:
    """Ковзний expectancy (R/угоду) за останні `window` угод < порогу -> stale.
    Менше `window` угод — прапорець НЕ піднімається (мало даних, не сигнал).
    Sharpe рахується для інформації; прапорець — за expectancy, бо в конфізі
    один поріг (`staleness_expectancy_min`)."""
    tail = list(pnl_r)[-window:]
    if len(tail) < window:
        return StalenessResult(False, len(tail), None, None, min_expectancy, f"insufficient_trades ({len(tail)}<{window})")
    e, s = expectancy(tail), sharpe(tail)
    stale = e < min_expectancy
    reason = f"rolling expectancy {e:.3f}R over last {window} trades {'<' if stale else '>='} threshold {min_expectancy:.3f}R"
    return StalenessResult(stale, len(tail), e, s, min_expectancy, reason)


def set_staleness_flag(store: StateStore, result: StalenessResult) -> None:
    """Дашборд читає `runtime_flags.recalibration_needed` (+ причину)."""
    store.set_runtime_flag(FLAG_RECALIBRATION_NEEDED, "1" if result.stale else "0")
    store.set_runtime_flag(FLAG_RECALIBRATION_REASON, result.reason)


def calibration_due(store: StateStore, cs: CalibrationSettings, now: Optional[datetime] = None) -> tuple[bool, str]:
    """Каданс: щомісяця (`cadence_days`) АБО після `cadence_trades` виконаних
    угод (`order_acks.executed`) — що настане раніше."""
    now = now or datetime.now(timezone.utc)
    last_iso = store.get_runtime_flag(FLAG_LAST_CALIBRATION_AT)
    if not last_iso:
        return True, "never_calibrated"
    last = datetime.fromisoformat(last_iso)
    days = (now - last).total_seconds() / 86400.0
    if days >= cs.cadence_days:
        return True, f"{days:.1f} днів з останнього калібрування >= cadence_days={cs.cadence_days}"
    n = store.count_executed_acks_since(last_iso)
    if n >= cs.cadence_trades:
        return True, f"{n} виконаних угод з останнього калібрування >= cadence_trades={cs.cadence_trades}"
    return False, f"не настав: {days:.1f} дн (<{cs.cadence_days}), {n} угод (<{cs.cadence_trades})"


# ============================================================================
# Нова config_version (п. 15)
# ============================================================================

def next_version(store: StateStore, today: Optional[date] = None) -> str:
    """`YYYY-MM-DD_vN`, N — наступний вільний номер за цю дату."""
    today = today or datetime.now(timezone.utc).date()
    prefix = f"{today.isoformat()}_v"
    used = [int(r["version"][len(prefix):]) for r in store.list_config_versions()
            if r["version"].startswith(prefix) and r["version"][len(prefix):].isdigit()]
    return f"{prefix}{max(used, default=0) + 1}"


def _fmt_weights(w: dict[str, float], keys: Sequence[str]) -> str:
    return "{" + ", ".join(f"{k}: {round(float(w[k]), 4)!r}" for k in keys) + "}"


def render_settings_text(
    text: str, strength: dict[str, float], scoring: dict[str, float], new_version: str,
) -> str:
    """Точкова заміна трьох рядків у settings.yaml (коментарі зберігаються —
    yaml.safe_dump їх би знищив). Кожен шаблон має збігтись РІВНО один раз, інакше
    ValueError; результат перевіряється повторним парсингом."""
    def sub_once(pattern: str, repl: str, src: str, what: str) -> str:
        new, n = re.subn(pattern, repl, src, flags=re.M)
        if n != 1:
            raise ValueError(f"settings.yaml: '{what}' знайдено {n} разів, очікується 1 — онови файл вручну")
        return new

    out = sub_once(r'^version:.*$', f'version: "{new_version}"', text, "version")
    out = sub_once(r'^(\s*strength_weights:\s*)\{[^}\n]*\}', lambda m: m.group(1) + _fmt_weights(strength, STRENGTH_KEYS), out, "levels.strength_weights")
    out = sub_once(r'^(\s*weights:\s*)\{[^}\n]*\}', lambda m: m.group(1) + _fmt_weights(scoring, SCORING_KEYS), out, "scoring.weights")

    parsed = yaml.safe_load(out)
    if parsed["version"] != new_version:
        raise ValueError("після заміни version не збігається")
    for k in STRENGTH_KEYS:
        if abs(parsed["levels"]["strength_weights"][k] - strength[k]) > 1e-4:
            raise ValueError(f"після заміни levels.strength_weights.{k} не збігається")
    for k in SCORING_KEYS:
        if abs(parsed["scoring"]["weights"][k] - scoring[k]) > 1e-4:
            raise ValueError(f"після заміни scoring.weights.{k} не збігається")
    return out


def write_new_config_version(
    config: AppConfig, strength: dict[str, float], scoring: dict[str, float], store: StateStore,
    note: str, today: Optional[date] = None, versions_dir: Optional[Path] = None,
) -> tuple[str, str]:
    """Стара версія архівується (`config/versions/settings_<old>.yaml`, не
    перезаписується), settings.yaml атомарно оновлюється, нова версія
    записується в `config_versions` з хешем. Повертає (version, sha256)."""
    src = config.source_path
    text = src.read_text(encoding="utf-8")
    versions_dir = versions_dir or (src.parent / "versions")
    versions_dir.mkdir(parents=True, exist_ok=True)

    store.record_config_version(config.version, config.file_hash, note="pre-calibration snapshot")   # ідемпотентно
    archive = versions_dir / f"settings_{config.version}.yaml"
    if not archive.exists():
        archive.write_text(text, encoding="utf-8")

    new_version = next_version(store, today)
    new_text = render_settings_text(text, strength, scoring, new_version)
    tmp = src.with_suffix(src.suffix + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, src)

    file_hash = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
    store.record_config_version(new_version, file_hash, note=note)
    store.set_runtime_flag(FLAG_LAST_CALIBRATION_AT, datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return new_version, file_hash


# ============================================================================
# Звіт
# ============================================================================

def _f(x: Optional[float], nd: int = 3) -> str:
    return "н/д" if x is None else f"{x:.{nd}f}"


def format_report(out: CalibrationOutcome, cs: CalibrationSettings, symbols: Sequence[str],
                  old_version: str, new_version: Optional[str]) -> str:
    L: list[str] = []
    L.append(f"# Калібрування ваг — {', '.join(symbols)}")
    L.append(f"config: {old_version} -> {new_version or '(не записано, --no-write)'}; мета strength: {cs.objective}; "
             f"вікна: train {cs.train_days}д / test {cs.test_days}д / крок {cs.step_days}д; фолдів: {len(out.folds)}")
    if len(symbols) == 1:
        L.append(f"УВАГА: ваги в конфізі глобальні — калібрування лише на {symbols[0]} буде застосовано до всіх символів.")
    L.append("")
    L.append("## Ваги: стара | підібрана | прийнята")
    L.append("| параметр | стара | підібрана | прийнята |")
    L.append("|---|---|---|---|")
    for k in STRENGTH_KEYS:
        L.append(f"| levels.strength_weights.{k} | {out.old_strength[k]:g} | {out.fitted_strength[k]:g} | {out.adopted_strength[k]:g} |")
    for k in SCORING_KEYS:
        L.append(f"| scoring.weights.{k} | {out.old_scoring[k]:g} | {out.fitted_scoring[k]:g} | {out.adopted_scoring[k]:g} |")
    L.append("")
    o = out.oos
    L.append("## Поза вибіркою (об'єднані фолди)")
    L.append("| метрика | старі ваги | нові ваги |")
    L.append("|---|---|---|")
    L.append(f"| угод | {int(o['n_trades_old'])} | {int(o['n_trades_new'])} |")
    L.append(f"| {cs.objective} | {_f(o['objective_old'])} | {_f(o['objective_new'])} |")
    L.append(f"| win rate | {_f(o['win_rate_old'])} | {_f(o['win_rate_new'])} |")
    L.append(f"| expectancy топ-{int(cs.scoring_keep_fraction * 100)}% за p̂ | {_f(o['ranking_old'])} | {_f(o['ranking_new'])} |")
    L.append("")
    L.append(f"Прийнято: strength={'так' if out.strength_adopted else 'ні'}, scoring={'так' if out.scoring_adopted else 'ні'}.")
    for n in out.notes:
        L.append(f"- {n}")
    return "\n".join(L) + "\n"


# ============================================================================
# CLI
# ============================================================================

def load_symbol_data(config: AppConfig, symbols: Sequence[str], files_dir: Path) -> SymbolData:
    data: SymbolData = {}
    for s in symbols:
        sc = config.symbol(s)
        h1 = load_csv(files_dir / csv_filename(s, "H1"), s, "H1", sc.digits, config.broker_gmt_offset_hours)
        m15 = load_csv(files_dir / csv_filename(s, "M15"), s, "M15", sc.digits, config.broker_gmt_offset_hours)
        data[s] = (h1, m15)
    return data


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m backtest.calibrate", description="Walk-forward калібрування ваг (п. 13.2)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--files-dir", type=Path, default=None, help="директорія з {symbol}_H1/M15.csv (за замовчуванням MT5_FILES_DIR або paths.mt5_files_dir)")
    ap.add_argument("--symbol", action="append", default=None, help="можна повторювати; за замовчуванням усі символи конфіга")
    ap.add_argument("--train-days", type=int, default=None)
    ap.add_argument("--test-days", type=int, default=None)
    ap.add_argument("--step-days", type=int, default=None)
    ap.add_argument("--objective", choices=["expectancy", "total_r", "sharpe"], default=None)
    ap.add_argument("--no-write", action="store_true", help="лише звіт: settings.yaml і SQLite не змінюються")
    ap.add_argument("--check-staleness", action="store_true", help="лише перевірка застарілості (бектест поточних ваг на останньому вікні) -> прапорець у SQLite")
    ap.add_argument("--check-due", action="store_true", help="лише перевірка каденсу перекалібрування")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None, backtest_fn: BacktestFn = default_backtest_fn) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config = AppConfig.load(args.config)
    cs = CalibrationSettings.from_config(
        config, train_days=args.train_days, test_days=args.test_days, step_days=args.step_days, objective=args.objective,
    )
    symbols = args.symbol or list(config.symbols)
    for s in symbols:
        if s not in config.symbols:
            log.error("Символ '%s' відсутній у конфізі: %s", s, list(config.symbols))
            return 2

    store = StateStore(config.state_db_path)   # окреме з'єднання (WAL) — не чіпає Singleton живого main.py
    try:
        if args.check_due:
            due, why = calibration_due(store, cs)
            print(("ПОТРІБНО: " if due else "НЕ ПОТРІБНО: ") + why)
            return 0

        if args.check_staleness:
            # РЕАЛІЗОВАНІ R живих угод мають пріоритет над симуляцією, якщо їх достатньо для вікна
            realized = store.list_realized_r(limit=max(cs.staleness_window_trades, 1) * 4)
            if len(realized) >= cs.staleness_window_trades:
                res = evaluate_staleness(realized, cs.staleness_window_trades, cs.staleness_expectancy_min)
                set_staleness_flag(store, res)
                print(("ЗАСТАРІЛО [реалізовані R]: " if res.stale else "ОК [реалізовані R]: ") + res.reason)
                return 0

        files_dir = args.files_dir or Path(os.path.expanduser(os.environ.get("MT5_FILES_DIR") or str(config.mt5_files_dir)))
        if not files_dir.is_dir():
            log.error("Директорія з CSV не існує: %s", files_dir)
            return 2
        data = load_symbol_data(config, symbols, files_dir)

        if args.check_staleness:
            last = max(b.bar_time_dt for _, (_, m15) in data.items() for b in m15)
            trades = run_window(data, last - timedelta(days=cs.train_days), last + timedelta(seconds=1), config, cs, backtest_fn)
            res = evaluate_staleness([t.pnl_r for t in trades], cs.staleness_window_trades, cs.staleness_expectancy_min)
            set_staleness_flag(store, res)
            print(("ЗАСТАРІЛО: " if res.stale else "ОК: ") + res.reason)
            return 0

        out = run_walk_forward(data, config, cs, backtest_fn)
        new_version: Optional[str] = None
        if not args.no_write:
            note = (f"calibration {','.join(symbols)}: strength_adopted={out.strength_adopted} scoring_adopted={out.scoring_adopted}; "
                    f"oos {cs.objective} {_f(out.oos['objective_old'])}->{_f(out.oos['objective_new'])}")
            new_version, _ = write_new_config_version(config, out.adopted_strength, out.adopted_scoring, store, note)
            store.set_runtime_flag(FLAG_RECALIBRATION_NEEDED, "0")
            store.set_runtime_flag(FLAG_RECALIBRATION_REASON, f"calibrated {new_version}")
        report = format_report(out, cs, symbols, config.version, new_version)
        print(report)
        if new_version:
            logs_dir = Path(config.get("paths", "logs_dir"))
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"calibration_{new_version}.md").write_text(report, encoding="utf-8")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
