"""
Етап 6 — backtest/study.py [Архітектурне рішення] (п. 13, застосування)

Оркестратор ПРОГОНУ калібрування на реальній історії. Жодної нової торгової
логіки: усе рахують `backtest/engine.py` і `backtest/calibrate.py`, тут лише
послідовність кроків, чесний поділ історії та єдиний звіт.

================================ Схема ====================================
Історія кожного символу ділиться ОДНИМ спільним календарним рубежем `cutoff`
(= остання M15-дата - `oos_days`):

    [ початок ............ cutoff ) [ cutoff ........ кінець ]
       in-sample (IS)                 hold-out OOS

1. Гіпотези п. 13.1 — на IS-угодах з ПОТОЧНИМИ вагами (нічого не підганяється):
     A. RR >= 3 -> чи вистачає win rate понад беззбитковий 1/(1+RR), t-stat expectancy
     B. `approach_bias` -> чи групи угод за ознакою підходу різняться (Welch t)
     C. p̂ (ml_probability) -> чи верхня половина за p̂ краща за нижню (інформативно:
        p̂ ніде не гейт, див. calibrate.py)
2. `run_walk_forward()` — ЛИШЕ на IS-даних (ваги ніколи не бачать hold-out).
3. Hold-out OOS: старі vs прийняті ваги, по кожному символу окремо + разом
   (win rate, expectancy, Sharpe, max просадка в R).
4. (опційно, `--sensitivity`) одновимірний свіп конфіг-констант, що
   calibrate.py не чіпає (`sl_tech_offset_points`, `gas_tank_local_extreme_lookback_bars`,
   `trade_lifecycle.max_bars_open`) — ЛИШЕ звіт на IS, автоматично не застосовується.
5. (опційно, `--apply`) settings.yaml оновлюється прийнятими вагами, нова
   `config_version` пишеться в SQLite (та сама `write_new_config_version`, що в
   calibrate.py — стара версія архівується, не перезаписується).
6. Один консолідований звіт: `logs/stage6_study_{date}.md`.

Ваги в конфізі ГЛОБАЛЬНІ, тому калібрування — на всіх вибраних символах разом;
OOS-цифри — по кожному символу окремо.

Запуск:
    python -m backtest.study                          # звіт, нічого не змінюється
    python -m backtest.study --sensitivity            # + свіп констант
    python -m backtest.study --apply                  # + запис ваг і нової config_version
    python -m backtest.study --symbol EURUSD --oos-days 540

[Інженерне рішення] Константи, що живуть у коді, а не в settings.yaml
(`AVG_BAR_SIZE_WINDOW`, `HISTORICAL_REPEAT_SPAN_DAYS`, `MIRROR_TOLERANCE_EPS_MULT`),
цим інструментом не калібруються — для них потрібне явне винесення в конфіг;
звіт про це нагадує.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

from backtest.calibrate import (
    FLAG_RECALIBRATION_NEEDED, FLAG_RECALIBRATION_REASON, SCORING_KEYS, STRENGTH_KEYS,
    BacktestFn, CalibrationOutcome, CalibrationSettings, SymbolData, default_backtest_fn, expectancy,
    load_symbol_data, memoize_backtest, objective_value, run_walk_forward, run_window, score_with,
    scoring_components, sharpe, top_fraction_expectancy, write_new_config_version,
)
from backtest.engine import ClosedTrade
from config.symbol_configs import DEFAULT_CONFIG_PATH, AppConfig
from state.store import StateStore

log = logging.getLogger("gerchik.study")

_EPS = 1e-12

# Свіп констант з settings.yaml, яких calibrate.py не чіпає (report-only).
SENSITIVITY_GRID: dict[tuple[str, str], list[float]] = {
    ("risk", "sl_tech_offset_points"): [1.0, 1.5, 2.0],
    ("risk", "gas_tank_local_extreme_lookback_bars"): [10, 20, 40],
    ("trade_lifecycle", "max_bars_open"): [12, 20, 32],
}

CODE_CONSTANTS_NOTE = (
    "Константи в коді (`AVG_BAR_SIZE_WINDOW`, `HISTORICAL_REPEAT_SPAN_DAYS`, "
    "`MIRROR_TOLERANCE_EPS_MULT`) цим прогоном НЕ калібруються — їх немає в settings.yaml. "
    "Щоб їх підбирати, спершу винести в конфіг."
)


# ============================================================================
# Параметри
# ============================================================================

@dataclass(frozen=True)
class StudySettings:
    oos_days: int = 365            # довжина hold-out відрізка в кінці історії
    min_group_trades: int = 15     # менше угод у групі -> вердикт "недостатньо даних"
    t_threshold: float = 2.0       # |t| >= порогу -> різницю вважаємо значущою
    sensitivity: bool = False

    def __post_init__(self) -> None:
        if self.oos_days <= 0:
            raise ValueError("oos_days має бути > 0")
        if self.min_group_trades < 2:
            raise ValueError("min_group_trades має бути >= 2")
        if self.t_threshold <= 0:
            raise ValueError("t_threshold має бути > 0")


# ============================================================================
# Метрики
# ============================================================================

@dataclass(frozen=True)
class Metrics:
    n: int
    win_rate: Optional[float]
    expectancy: Optional[float]
    sharpe: Optional[float]
    total_r: float
    max_dd_r: float
    avg_rr: Optional[float]


def max_drawdown_r(pnls: Sequence[float]) -> float:
    """Максимальна просадка кривої кумулятивного PnL в R (peak-to-trough, старт із 0)."""
    cum = peak = dd = 0.0
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return dd


def _win_rate(pnls: Sequence[float]) -> Optional[float]:
    closed = [p for p in pnls if p != 0]
    return (sum(1 for p in closed if p > 0) / len(closed)) if closed else None


def compute_metrics(trades: Sequence[ClosedTrade]) -> Metrics:
    ordered = sorted(trades, key=lambda t: t.entry_bar_time)
    pnls = [t.pnl_r for t in ordered]
    return Metrics(
        n=len(ordered),
        win_rate=_win_rate(pnls),
        expectancy=expectancy(pnls) if pnls else None,
        sharpe=sharpe(pnls) if len(pnls) >= 2 else None,
        total_r=sum(pnls),
        max_dd_r=max_drawdown_r(pnls),
        avg_rr=statistics.fmean(t.rr_planned for t in ordered) if ordered else None,
    )


def mean_t_stat(x: Sequence[float]) -> Optional[float]:
    """t-статистика H0: mean = 0."""
    n = len(x)
    if n < 2:
        return None
    sd = statistics.stdev(x)
    if sd < _EPS:
        return None
    return statistics.fmean(x) / (sd / math.sqrt(n))


def welch_t(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """t-статистика Welch для різниці середніх (a - b)."""
    if len(a) < 2 or len(b) < 2:
        return None
    denom = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    if denom < _EPS:
        return None
    return (statistics.fmean(a) - statistics.fmean(b)) / denom


# ============================================================================
# Гіпотези п. 13.1
# ============================================================================

@dataclass(frozen=True)
class GroupStat:
    label: str
    n: int
    win_rate: Optional[float]
    expectancy: Optional[float]
    t_vs_rest: Optional[float]


@dataclass
class HypothesisResult:
    n_trades: int
    # A. RR >= rr_min
    avg_rr: Optional[float] = None
    breakeven_win_rate: Optional[float] = None
    win_rate: Optional[float] = None
    expectancy: Optional[float] = None
    t_expectancy: Optional[float] = None
    verdict_rr: str = "недостатньо даних"
    # B. approach_bias
    bias_groups: list[GroupStat] = field(default_factory=list)
    verdict_bias: str = "недостатньо даних"
    # (довідково) signal_type
    type_groups: list[GroupStat] = field(default_factory=list)
    # C. p̂
    top_half_expectancy: Optional[float] = None
    bottom_half_expectancy: Optional[float] = None
    t_ranking: Optional[float] = None
    verdict_ranking: str = "недостатньо даних"


def _group_stats(trades: Sequence[ClosedTrade], key) -> list[GroupStat]:
    labels = sorted({key(t) for t in trades})
    out: list[GroupStat] = []
    for lab in labels:
        grp = [t.pnl_r for t in trades if key(t) == lab]
        rest = [t.pnl_r for t in trades if key(t) != lab]
        out.append(GroupStat(lab, len(grp), _win_rate(grp), expectancy(grp) if grp else None, welch_t(grp, rest)))
    return out


def analyze_hypotheses(trades: Sequence[ClosedTrade], ss: StudySettings) -> HypothesisResult:
    res = HypothesisResult(n_trades=len(trades))
    if not trades:
        return res
    pnls = [t.pnl_r for t in trades]
    res.avg_rr = statistics.fmean(t.rr_planned for t in trades)
    res.breakeven_win_rate = 1.0 / (1.0 + res.avg_rr) if res.avg_rr > -1 else None
    res.win_rate = _win_rate(pnls)
    res.expectancy = expectancy(pnls)
    res.t_expectancy = mean_t_stat(pnls)

    # A
    if len(trades) >= ss.min_group_trades and res.t_expectancy is not None:
        if res.t_expectancy >= ss.t_threshold:
            res.verdict_rr = "підтверджено (expectancy > 0, значуще)"
        elif res.t_expectancy <= -ss.t_threshold:
            res.verdict_rr = "спростовано (expectancy < 0, значуще)"
        else:
            res.verdict_rr = "не підтверджено (expectancy статистично не відрізняється від 0)"

    # B
    res.bias_groups = _group_stats(trades, lambda t: t.approach_bias)
    res.type_groups = _group_stats(trades, lambda t: t.signal_type)
    testable = [g for g in res.bias_groups if g.n >= ss.min_group_trades and g.t_vs_rest is not None
                and (len(trades) - g.n) >= ss.min_group_trades]
    if testable:
        best = max(testable, key=lambda g: abs(g.t_vs_rest))
        if abs(best.t_vs_rest) >= ss.t_threshold:
            res.verdict_bias = f"передбачає (найсильніша група: {best.label}, t={best.t_vs_rest:+.2f})"
        else:
            res.verdict_bias = "не передбачає (жодна група значуще не відрізняється від решти)"

    # C
    ranked = sorted(trades, key=lambda t: -t.ml_probability)
    half = len(ranked) // 2
    if half >= ss.min_group_trades:
        top = [t.pnl_r for t in ranked[:half]]
        bottom = [t.pnl_r for t in ranked[-half:]]
        res.top_half_expectancy, res.bottom_half_expectancy = expectancy(top), expectancy(bottom)
        res.t_ranking = welch_t(top, bottom)
        if res.t_ranking is not None:
            res.verdict_ranking = ("ранжує" if res.t_ranking >= ss.t_threshold
                                   else "не ранжує (верхня половина значуще не краща)")
    return res


# ============================================================================
# Чутливість констант (report-only)
# ============================================================================

@dataclass(frozen=True)
class SensitivityRow:
    param: str
    value: float
    is_base: bool
    n_trades: int
    objective: Optional[float]


def run_sensitivity(
    data: SymbolData, start: datetime, end: datetime, config: AppConfig, cs: CalibrationSettings,
    backtest_fn: BacktestFn,
) -> list[SensitivityRow]:
    """Одновимірний свіп на [start, end). ВАЖЛИВО: `backtest_fn` сюди має приходити БЕЗ
    `memoize_backtest` — ключ кешу враховує лише `strength_weights`, тож для інших
    параметрів конфіга він повертав би чужі результати."""
    rows: list[SensitivityRow] = []
    for keys, candidates in SENSITIVITY_GRID.items():
        base = config.get(*keys)
        values = sorted(set(list(candidates) + ([base] if base is not None else [])))
        for v in values:
            cfg = config.with_overrides({keys: v})
            trades = run_window(data, start, end, cfg, cs, backtest_fn)
            obj = objective_value(trades, cs.objective) if len(trades) >= cs.min_train_trades else None
            rows.append(SensitivityRow(".".join(keys), v, v == base, len(trades), obj))
    return rows


# ============================================================================
# Основний прогін
# ============================================================================

@dataclass
class SymbolStudy:
    symbol: str
    is_first: Optional[datetime]
    n_is_m15: int
    n_oos_m15: int
    hypotheses: HypothesisResult
    oos_old: list[ClosedTrade]
    oos_new: list[ClosedTrade]
    ranking_old: Optional[float]
    ranking_new: Optional[float]


@dataclass
class StudyResult:
    first: datetime
    cutoff: datetime
    last: datetime
    per_symbol: list[SymbolStudy]
    pooled_hypotheses: HypothesisResult
    outcome: CalibrationOutcome
    sensitivity: list[SensitivityRow]
    warnings: list[str]


def _restrict(data: SymbolData, symbol: str) -> SymbolData:
    return {symbol: data[symbol]}


def run_study(
    data: SymbolData, config: AppConfig, cs: CalibrationSettings, ss: StudySettings,
    backtest_fn: BacktestFn = default_backtest_fn,
) -> StudyResult:
    all_m15 = [b for _, (_, m15) in data.items() for b in m15]
    if not all_m15:
        raise ValueError("Немає M15-барів для прогону")
    first = min(b.bar_time_dt for b in all_m15)
    last = max(b.bar_time_dt for b in all_m15)
    cutoff = last - timedelta(days=ss.oos_days)
    if cutoff <= first:
        raise ValueError(f"Історія ({first.date()}..{last.date()}) коротша за oos_days={ss.oos_days}")

    warnings: list[str] = []
    is_span_days = (cutoff - first).days
    if is_span_days < cs.train_days + cs.test_days:
        warnings.append(
            f"in-sample {is_span_days} дн < train_days+test_days={cs.train_days + cs.test_days}: "
            f"walk-forward не матиме фолдів, ваги залишаться старими"
        )

    end = last + timedelta(seconds=1)
    memo_fn = memoize_backtest(backtest_fn)   # лише для прогонів, де змінюються тільки strength_weights

    # --- in-sample дані: жодного бару >= cutoff (ні M15, ні H1) ---
    data_is: SymbolData = {
        s: ([b for b in h1 if b.bar_time_dt < cutoff], [b for b in m15 if b.bar_time_dt < cutoff])
        for s, (h1, m15) in data.items()
    }

    # --- 1. гіпотези п. 13.1 на IS з поточними вагами ---
    is_trades_by_symbol: dict[str, list[ClosedTrade]] = {}
    for s in data:
        if not data_is[s][1]:
            warnings.append(f"{s}: немає M15-барів до cutoff {cutoff.date()} — символ пропущено в in-sample")
            is_trades_by_symbol[s] = []
            continue
        log.info("[%s] базовий бектест in-sample %s..%s", s, first.date(), cutoff.date())
        is_trades_by_symbol[s] = run_window(_restrict(data_is, s), first, cutoff, config, cs, memo_fn)
    pooled_is = sorted((t for ts in is_trades_by_symbol.values() for t in ts), key=lambda t: t.entry_bar_time)

    # --- 2. walk-forward лише на IS ---
    log.info("Walk-forward калібрування на in-sample (hold-out не використовується)")
    outcome = run_walk_forward(data_is, config, cs, memo_fn)

    # --- 3. hold-out: старі vs прийняті ваги ---
    cfg_new = config.with_overrides({
        ("levels", "strength_weights"): outcome.adopted_strength,
        ("scoring", "weights"): outcome.adopted_scoring,
    })
    per_symbol: list[SymbolStudy] = []
    for s, (h1, m15) in data.items():
        n_oos = sum(1 for b in m15 if b.bar_time_dt >= cutoff)
        if n_oos == 0:
            warnings.append(f"{s}: немає M15-барів у hold-out [{cutoff.date()}..{last.date()}]")
            old_tr, new_tr = [], []
        else:
            log.info("[%s] hold-out OOS %s..%s: старі vs нові ваги", s, cutoff.date(), last.date())
            old_tr = run_window(_restrict(data, s), cutoff, end, config, cs, memo_fn)
            new_tr = run_window(_restrict(data, s), cutoff, end, cfg_new, cs, memo_fn)
        r_old = r_new = None
        if new_tr:
            comps = scoring_components(new_tr, cfg_new)
            pnls = [t.pnl_r for t in new_tr]
            r_old = top_fraction_expectancy(pnls, score_with(outcome.old_scoring, comps), cs.scoring_keep_fraction)
            r_new = top_fraction_expectancy(pnls, score_with(outcome.adopted_scoring, comps), cs.scoring_keep_fraction)
        if 0 < len(new_tr) < ss.min_group_trades:
            warnings.append(f"{s}: лише {len(new_tr)} угод у hold-out — висновки статистично слабкі")
        per_symbol.append(SymbolStudy(
            symbol=s, is_first=min((b.bar_time_dt for b in m15), default=None),
            n_is_m15=len(data_is[s][1]), n_oos_m15=n_oos,
            hypotheses=analyze_hypotheses(is_trades_by_symbol.get(s, []), ss),
            oos_old=old_tr, oos_new=new_tr, ranking_old=r_old, ranking_new=r_new,
        ))

    # --- 4. чутливість (report-only), сирий backtest_fn без кешу ---
    sensitivity: list[SensitivityRow] = []
    if ss.sensitivity:
        cfg_is = config.with_overrides({("levels", "strength_weights"): outcome.adopted_strength})
        log.info("Свіп констант на in-sample (%d бектестів × символи)", sum(len(v) + 1 for v in SENSITIVITY_GRID.values()))
        sensitivity = run_sensitivity(data_is, first, cutoff, cfg_is, cs, backtest_fn)

    return StudyResult(
        first=first, cutoff=cutoff, last=last, per_symbol=per_symbol,
        pooled_hypotheses=analyze_hypotheses(pooled_is, ss), outcome=outcome,
        sensitivity=sensitivity, warnings=warnings,
    )


# ============================================================================
# Звіт (один консолідований .md)
# ============================================================================

def _f(x: Optional[float], nd: int = 3) -> str:
    return "н/д" if x is None else f"{x:.{nd}f}"


def _pct(x: Optional[float]) -> str:
    return "н/д" if x is None else f"{x * 100:.1f}%"


def _metrics_row(label: str, m: Metrics) -> str:
    return f"| {label} | {m.n} | {_pct(m.win_rate)} | {_f(m.expectancy)} | {_f(m.sharpe)} | {_f(m.total_r, 2)} | {_f(m.max_dd_r, 2)} |"


def format_study_report(
    res: StudyResult, cs: CalibrationSettings, ss: StudySettings, old_version: str, new_version: Optional[str],
) -> str:
    o = res.outcome
    L: list[str] = []
    L.append("# Етап 6 — калібрування на реальній історії")
    L.append(f"config: {old_version} -> {new_version or '(не записано; запуск без --apply)'}; мета strength: {cs.objective}")
    L.append(f"історія: {res.first.date()} .. {res.last.date()}; in-sample до {res.cutoff.date()}, "
             f"hold-out OOS {ss.oos_days} дн ({res.cutoff.date()} .. {res.last.date()})")
    L.append("")

    # 1. гіпотези
    L.append("## 1. Гіпотеза п. 13.1 (in-sample, поточні ваги)")
    L.append("| символ | угод | avg RR | беззбитк. WR | WR | expectancy (R) | t | RR>=3 |")
    L.append("|---|---|---|---|---|---|---|---|")
    rows = [(s.symbol, s.hypotheses) for s in res.per_symbol] + [("УСІ", res.pooled_hypotheses)]
    for name, h in rows:
        L.append(f"| {name} | {h.n_trades} | {_f(h.avg_rr, 2)} | {_pct(h.breakeven_win_rate)} | {_pct(h.win_rate)} | "
                 f"{_f(h.expectancy)} | {_f(h.t_expectancy, 2)} | {h.verdict_rr} |")
    L.append("")
    L.append("### approach_bias (in-sample)")
    L.append("| символ | група | угод | WR | expectancy (R) | t vs решта |")
    L.append("|---|---|---|---|---|---|")
    for name, h in rows:
        for g in h.bias_groups:
            L.append(f"| {name} | {g.label} | {g.n} | {_pct(g.win_rate)} | {_f(g.expectancy)} | {_f(g.t_vs_rest, 2)} |")
    L.append("")
    for name, h in rows:
        L.append(f"- {name}: approach_bias — {h.verdict_bias}; p̂-ранжування — {h.verdict_ranking} "
                 f"(топ-half {_f(h.top_half_expectancy)}R vs bottom-half {_f(h.bottom_half_expectancy)}R, t={_f(h.t_ranking, 2)})")
    L.append("")

    # 2. константи
    L.append("## 2. Які константи змінились")
    L.append("| параметр | стара | підібрана | прийнята |")
    L.append("|---|---|---|---|")
    for k in STRENGTH_KEYS:
        L.append(f"| levels.strength_weights.{k} | {o.old_strength[k]:g} | {o.fitted_strength[k]:g} | {o.adopted_strength[k]:g} |")
    for k in SCORING_KEYS:
        L.append(f"| scoring.weights.{k} | {o.old_scoring[k]:g} | {o.fitted_scoring[k]:g} | {o.adopted_scoring[k]:g} |")
    L.append("")
    L.append(f"Прийнято: strength={'так' if o.strength_adopted else 'ні'}, scoring={'так' if o.scoring_adopted else 'ні'}; "
             f"фолдів walk-forward: {len(o.folds)}. Причини (з калібратора):")
    for n in o.notes or ["—"]:
        L.append(f"- {n}")
    L.append("")

    # 3. OOS
    L.append("## 3. Hold-out OOS: старі vs нові ваги")
    L.append("| символ / ваги | угод | win rate | expectancy (R) | Sharpe | total R | max DD (R) |")
    L.append("|---|---|---|---|---|---|---|")
    for s in res.per_symbol:
        L.append(_metrics_row(f"{s.symbol} / старі", compute_metrics(s.oos_old)))
        L.append(_metrics_row(f"{s.symbol} / нові", compute_metrics(s.oos_new)))
    all_old = [t for s in res.per_symbol for t in s.oos_old]
    all_new = [t for s in res.per_symbol for t in s.oos_new]
    L.append(_metrics_row("УСІ / старі", compute_metrics(all_old)))
    L.append(_metrics_row("УСІ / нові", compute_metrics(all_new)))
    L.append("")
    L.append(f"| символ | expectancy топ-{int(cs.scoring_keep_fraction * 100)}% за p̂: старі | нові |")
    L.append("|---|---|---|")
    for s in res.per_symbol:
        L.append(f"| {s.symbol} | {_f(s.ranking_old)} | {_f(s.ranking_new)} |")
    L.append("")
    L.append("Sharpe — на угоду (без анулізації); win rate рахується без угод з pnl_r == 0. "
             "Якщо 'старі' == 'нові' — прийняті ваги не змінили набір угод.")
    L.append("")

    # 4. чутливість
    if res.sensitivity:
        L.append("## 4. Чутливість констант (in-sample, лише звіт — автоматично не застосовується)")
        L.append(f"| параметр | значення | угод | {cs.objective} |")
        L.append("|---|---|---|---|")
        for r in res.sensitivity:
            mark = " (поточне)" if r.is_base else ""
            L.append(f"| {r.param} | {r.value:g}{mark} | {r.n_trades} | {_f(r.objective)} |")
        L.append("")

    # 5. зауваги
    L.append("## Зауваги")
    for w in res.warnings:
        L.append(f"- {w}")
    L.append("- Ваги в конфізі глобальні: калібрування спільне для всіх символів, OOS показано по кожному окремо.")
    L.append("- XAUUSD: `point_size` у settings.yaml — типове значення; звірити з реальним брокером (п. 19.1) до інтерпретації цифр.")
    L.append(f"- {CODE_CONSTANTS_NOTE}")
    return "\n".join(L) + "\n"


# ============================================================================
# CLI
# ============================================================================

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m backtest.study", description="Етап 6: калібрування на реальній історії")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--files-dir", type=Path, default=None, help="директорія з {symbol}_H1/M15.csv (за замовчуванням MT5_FILES_DIR або paths.mt5_files_dir)")
    ap.add_argument("--symbol", action="append", default=None, help="можна повторювати; за замовчуванням усі символи конфіга")
    ap.add_argument("--oos-days", type=int, default=StudySettings.oos_days, help="довжина hold-out в кінці історії")
    ap.add_argument("--min-group-trades", type=int, default=StudySettings.min_group_trades)
    ap.add_argument("--t-threshold", type=float, default=StudySettings.t_threshold)
    ap.add_argument("--train-days", type=int, default=None)
    ap.add_argument("--test-days", type=int, default=None)
    ap.add_argument("--step-days", type=int, default=None)
    ap.add_argument("--objective", choices=["expectancy", "total_r", "sharpe"], default=None)
    ap.add_argument("--sensitivity", action="store_true", help="додатково: свіп констант із settings.yaml (повільно)")
    ap.add_argument("--apply", action="store_true", help="записати прийняті ваги в settings.yaml і нову config_version в SQLite")
    ap.add_argument("--report-path", type=Path, default=None, help="куди писати звіт (за замовчуванням logs/stage6_study_{date}.md)")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None, backtest_fn: BacktestFn = default_backtest_fn) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config = AppConfig.load(args.config)
    cs = CalibrationSettings.from_config(
        config, train_days=args.train_days, test_days=args.test_days, step_days=args.step_days, objective=args.objective,
    )
    ss = StudySettings(
        oos_days=args.oos_days, min_group_trades=args.min_group_trades, t_threshold=args.t_threshold,
        sensitivity=args.sensitivity,
    )
    symbols = args.symbol or list(config.symbols)
    for s in symbols:
        if s not in config.symbols:
            log.error("Символ '%s' відсутній у конфізі: %s", s, list(config.symbols))
            return 2

    files_dir = args.files_dir or Path(os.path.expanduser(os.environ.get("MT5_FILES_DIR") or str(config.mt5_files_dir)))
    if not files_dir.is_dir():
        log.error("Директорія з CSV не існує: %s", files_dir)
        return 2
    data = load_symbol_data(config, symbols, files_dir)

    result = run_study(data, config, cs, ss, backtest_fn)

    new_version: Optional[str] = None
    if args.apply:
        o = result.outcome
        m_old = compute_metrics([t for s in result.per_symbol for t in s.oos_old])
        m_new = compute_metrics([t for s in result.per_symbol for t in s.oos_new])
        note = (f"stage6 study {','.join(symbols)}: strength_adopted={o.strength_adopted} scoring_adopted={o.scoring_adopted}; "
                f"hold-out {ss.oos_days}d expectancy {_f(m_old.expectancy)}->{_f(m_new.expectancy)}")
        store = StateStore(config.state_db_path)   # окреме з'єднання (WAL) — не чіпає Singleton живого main.py
        try:
            new_version, _ = write_new_config_version(config, o.adopted_strength, o.adopted_scoring, store, note)
            store.set_runtime_flag(FLAG_RECALIBRATION_NEEDED, "0")
            store.set_runtime_flag(FLAG_RECALIBRATION_REASON, f"stage6 study {new_version}")
        finally:
            store.close()

    report = format_study_report(result, cs, ss, config.version, new_version)
    print(report)
    path = args.report_path
    if path is None:
        logs_dir = Path(config.get("paths", "logs_dir"))
        path = logs_dir / f"stage6_study_{datetime.now(timezone.utc).date().isoformat()}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    log.info("Звіт: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
