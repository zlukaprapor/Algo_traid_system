"""
Модуль 2 — levels/level_engine.py

Ідентифікація рівнів лише на H1 (п. 1.1). Формули — п. 11.1.

Дві операції з різною вартістю (п. 19.4):
- `identify_levels()` + `build_levels_offline()` — повний прохід по всій
  історії. Одноразово при першому запуску або вручну (`--rebuild`).
- `update_on_new_h1_bar()` — інкремент: лише (а) дотик/паранормальність
  нового бару відносно ВЖЕ існуючих active_levels, (б) оновлення
  touches/false_breakouts/strength зачеплених рівнів, (в) пруннінг.
  Нових рівнів на інкременті НЕ створює (повний рескан — окрема команда).

FB(L) (кількість хибних пробоїв) рахує Модуль 3 (pattern_classifier) під
час класифікації на M15 і зголошує назад через `record_false_breakout()`
з цього модуля — level_engine сам не класифікує false breakout.

σ(L) формула лінійна за touches/FB із фіксованими на момент створення
рівня бустами (paranormal/historical/mirror) — тому інкремент рахується
як `strength += weight`, без перерахунку історичного/дзеркального
прапорця щоразу (він міняється рідко й перераховується лише при
повному рескані).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal, Optional

from config.symbol_configs import AppConfig
from data.loader import Bar
from state.store import StateStore
from utils.pipeline_log import Check, PipelineLogger

LevelType = Literal["support", "resistance"]

BAR_TIME_FMT = "%Y.%m.%dT%H:%M"

# Вікно усереднення розміру бару для паранормальності (11.1.2) і для
# S̄_m(i) підходу (11.2.3). Не винесено в settings.yaml явно в ТЗ —
# зафіксовано тут як інженерне рішення, підлягає каліброванню (п. 13.2)
# нарівні з іншими вагами.
AVG_BAR_SIZE_WINDOW = 20

# Поріг "історичного повтору" рівня (11.1.3, w4) — рівень, дотики якого
# розтягнуті на довший період, вважається підтвердженим часом.
# Інженерне рішення, калібрується.
HISTORICAL_REPEAT_SPAN_DAYS = 180

# Толеранс для "дзеркального рівня" (w5) — інший рівень протилежного типу
# на приблизно тій самій ціні (типова ознака флipу support<->resistance).
MIRROR_TOLERANCE_EPS_MULT = 2.0


def _parse(bar_time_raw: str) -> datetime:
    return datetime.strptime(bar_time_raw, BAR_TIME_FMT)


def _format(dt: datetime) -> str:
    return dt.strftime(BAR_TIME_FMT)


def bar_size(bar: Bar) -> float:
    return bar.high - bar.low


def true_range(bars: list[Bar], i: int) -> float:
    """TR_i = max(H-L, |H-C_{i-1}|, |L-C_{i-1}|) — п. 11.0."""
    if i == 0:
        return bar_size(bars[i])
    prev_close = bars[i - 1].close
    return max(
        bars[i].high - bars[i].low,
        abs(bars[i].high - prev_close),
        abs(bars[i].low - prev_close),
    )


def average_bar_size(bars: list[Bar], i: int, m: int = AVG_BAR_SIZE_WINDOW) -> float:
    """S̄_m(i) — середній розмір m попередніх барів (не включаючи i)."""
    start = max(0, i - m)
    window = bars[start:i]
    if not window:
        return 0.0
    return sum(bar_size(b) for b in window) / len(window)


def is_paranormal_bar(bars: list[Bar], i: int, mult: float, m: int = AVG_BAR_SIZE_WINDOW) -> bool:
    """11.1.2: S_i >= mult * S̄_m(i)."""
    if i == 0:
        return False
    avg = average_bar_size(bars, i, m)
    if avg <= 0:
        return False
    return bar_size(bars[i]) >= mult * avg


@dataclass
class LevelCandidate:
    price: float
    level_type: LevelType
    touch_indices: list[int] = field(default_factory=list)
    touch_times: list[str] = field(default_factory=list)   # bar_time_raw, наскрізь
    is_paranormal: bool = False
    false_breakouts: int = 0


@dataclass
class _ExtremePoint:
    index: int
    bar_time: str
    price: float
    kind: LevelType


def _collect_extreme_points(bars: list[Bar]) -> list[_ExtremePoint]:
    points: list[_ExtremePoint] = []
    for i, b in enumerate(bars):
        points.append(_ExtremePoint(i, b.bar_time_raw, b.high, "resistance"))
        points.append(_ExtremePoint(i, b.bar_time_raw, b.low, "support"))
    return points


def _cluster_by_price(points: list[_ExtremePoint], eps: float) -> list[list[_ExtremePoint]]:
    """Проста 1D агломеративна кластеризація: сортуємо за ціною, зливаємо
    точку в поточний кластер, якщо вона в межах ε від поточного
    середнього кластера."""
    pts_sorted = sorted(points, key=lambda p: p.price)
    clusters: list[list[_ExtremePoint]] = []
    current: list[_ExtremePoint] = []
    for p in pts_sorted:
        if not current:
            current = [p]
            continue
        cluster_mean = sum(x.price for x in current) / len(current)
        if abs(p.price - cluster_mean) <= eps:
            current.append(p)
        else:
            clusters.append(current)
            current = [p]
    if current:
        clusters.append(current)
    return clusters


def _refine_cluster(points: list[_ExtremePoint], eps: float) -> tuple[list[_ExtremePoint], float]:
    """Ітеративно відкидає точки, що виявляються за ε від фінального
    середнього кластера (11.1.1: 'жоден дотик не пробиває рівень більш
    ніж на ε, інакше рівень плаваючий')."""
    pts = list(points)
    for _ in range(3):
        if not pts:
            return [], 0.0
        mean = sum(p.price for p in pts) / len(pts)
        refined = [p for p in pts if abs(p.price - mean) <= eps]
        if len(refined) == len(pts):
            return refined, mean
        pts = refined
    mean = sum(p.price for p in pts) / len(pts) if pts else 0.0
    return pts, mean


def identify_levels(bars: list[Bar], symbol: str, config: AppConfig) -> list[LevelCandidate]:
    """Повний прохід по історії H1 -> кандидати рівнів, що пройшли
    валідність |T(L)| >= min_touches (11.1.1)."""
    sc = config.symbol(symbol)
    eps = sc.price_delta(config.get("levels", "eps_points"))
    min_touches = config.get("levels", "min_touches")
    paranormal_mult = config.get("levels", "paranormal_bar_mult")

    points = _collect_extreme_points(bars)
    candidates: list[LevelCandidate] = []
    for kind in ("resistance", "support"):
        kind_points = [p for p in points if p.kind == kind]
        for cluster in _cluster_by_price(kind_points, eps):
            refined, price = _refine_cluster(cluster, eps)
            touch_indices = sorted(set(p.index for p in refined))
            if len(touch_indices) < min_touches:
                continue
            touch_times = [bars[i].bar_time_raw for i in touch_indices]
            candidates.append(LevelCandidate(
                price=price, level_type=kind,
                touch_indices=touch_indices, touch_times=touch_times,
            ))

    paranormal_idx = {i for i in range(len(bars)) if is_paranormal_bar(bars, i, paranormal_mult)}
    for c in candidates:
        if paranormal_idx.intersection(c.touch_indices):
            c.is_paranormal = True

    return candidates


def _historical_flag(touch_times: list[str]) -> bool:
    if len(touch_times) < 2:
        return False
    dts = [_parse(t) for t in touch_times]
    return (max(dts) - min(dts)).days >= HISTORICAL_REPEAT_SPAN_DAYS


def _mirror_flag(candidate: LevelCandidate, all_candidates: list[LevelCandidate], eps: float) -> bool:
    tol = eps * MIRROR_TOLERANCE_EPS_MULT
    return any(
        other is not candidate
        and other.level_type != candidate.level_type
        and abs(other.price - candidate.price) <= tol
        for other in all_candidates
    )


def compute_strength(
    candidate: LevelCandidate, all_candidates: list[LevelCandidate], config: AppConfig, symbol: str,
) -> float:
    """σ(L) — п. 11.1.3. Лінійна комбінація, ваги з конфігу
    (`levels.strength_weights`), підлягають каліброванню (п. 13.2)."""
    w = config.get("levels", "strength_weights")
    eps = config.symbol(symbol).price_delta(config.get("levels", "eps_points"))
    touches = len(candidate.touch_indices)
    fb = candidate.false_breakouts
    paranormal = 1 if candidate.is_paranormal else 0
    historical = 1 if _historical_flag(candidate.touch_times) else 0
    mirror = 1 if _mirror_flag(candidate, all_candidates, eps) else 0
    return (
        w["touches"] * touches
        + w["false_breakouts"] * fb
        + w["paranormal"] * paranormal
        + w["historical"] * historical
        + w["mirror"] * mirror
    )


def _apply_pruning(symbol: str, config: AppConfig, store: StateStore, reference_bar_time_raw: str) -> None:
    """п. 11.1.4/17: старіння за max_age_days + обрізання найслабших
    понад max_active_levels_per_symbol."""
    max_age_days = config.get("levels", "max_age_days")
    max_count = config.get("levels", "max_active_levels_per_symbol")
    ref_dt = _parse(reference_bar_time_raw)
    cutoff = _format(ref_dt - timedelta(days=max_age_days))
    store.archive_stale_levels(symbol, cutoff)
    store.trim_excess_active_levels(symbol, max_count)


def build_levels_offline(
    bars: list[Bar], symbol: str, config: AppConfig, store: StateStore,
    logger: Optional[PipelineLogger] = None,
) -> list[LevelCandidate]:
    """Крок 3 з п. 10 — одноразовий повний прохід по історії H1, будує
    первинний набір active_levels у SQLite."""
    candidates = identify_levels(bars, symbol, config)
    min_touches = config.get("levels", "min_touches")

    for c in candidates:
        strength = compute_strength(c, candidates, config, symbol)
        store.insert_level(
            symbol=symbol, price=c.price, level_type=c.level_type, strength=strength,
            touches=len(c.touch_indices), false_breakouts=c.false_breakouts,
            is_paranormal=c.is_paranormal,
            first_touch_time=c.touch_times[0], last_touch_time=c.touch_times[-1],
        )
        if logger:
            logger.log(
                symbol=symbol, tf="H1", bar_time=c.touch_times[-1], module=2,
                module_name="level_engine",
                checks=[
                    Check("touch_count", len(c.touch_indices), f">= {min_touches}", True),
                    Check("is_paranormal", c.is_paranormal, "n/a", True),
                ],
                result="passed", next_module=3,
                extra={"level_price": c.price, "level_type": c.level_type, "strength": strength},
            )

    if bars:
        _apply_pruning(symbol, config, store, bars[-1].bar_time_raw)

    if logger and not candidates:
        logger.log(
            symbol=symbol, tf="H1", bar_time=bars[-1].bar_time_raw if bars else "",
            module=2, module_name="level_engine",
            checks=[Check("candidate_count", 0, f">= 1 with touches >= {min_touches}", False)],
            result="skipped", reason="no valid level clusters found in history",
        )
    return candidates


REFRESH_MATCH_EPS_MULT = 2.0   # [Інженерне рішення] свіжий кластер збігається з наявним рівнем, якщо |Δціни| <= mult*ε


def refresh_levels(
    bars_history: list[Bar], symbol: str, config: AppConfig, store: StateStore,
) -> dict[str, int]:
    """[Архітектурне рішення, відхилення від буквального п. 19.4] Періодична реконсиляція рівнів.

    Без неї `active_levels` будуються один раз і далі лише нарощують дотики (`update_on_new_h1_bar`
    нових рівнів не створює) — коли ціна йде в нову зону, біля неї рівнів немає взагалі, і сигналів 0
    (виявлено на реальній історії EURUSD, Етап 6). П. 7 ТЗ вимагає «H1-апдейт перебудовує рівні»,
    п. 19.4 забороняє повний рескан на кожен бар — тут компроміс: раз на `levels.refresh_every_h1_bars`
    барів ідентифікація рівнів на останніх `max_age_days` історії + злиття зі станом:

      1. активні рівні далі за `levels.max_distance_pct` від останнього close — архівуються;
      2. свіжі кластери, що вже збігаються з активним рівнем того ж типу (|Δ| <= 2ε) — пропускаються
         (стан `touches`/`rebound_stage` наявного рівня не скидається);
      3. інші кластери в межах `max_distance_pct` від ціни — додаються як нові рівні;
      4. звичайний пруннінг (вік + ліміт кількості).
    """
    stats = {"archived_far": 0, "inserted": 0}
    if not bars_history:
        return stats
    last = bars_history[-1]
    max_age_days = config.get("levels", "max_age_days")
    cutoff_dt = last.bar_time_dt - timedelta(days=max_age_days)
    start = len(bars_history)
    while start > 0 and bars_history[start - 1].bar_time_dt >= cutoff_dt:
        start -= 1
    window = bars_history[start:]

    sc = config.symbol(symbol)
    eps = sc.price_delta(config.get("levels", "eps_points"))
    max_dist = float(config.get("levels", "max_distance_pct", default=0.0) or 0.0) * last.close
    price = last.close

    active = store.get_active_levels(symbol)
    if max_dist > 0:
        far_ids = [r["id"] for r in active if abs(r["price"] - price) > max_dist]
        if far_ids:
            stats["archived_far"] = store.archive_levels_by_ids(far_ids)
            active = [r for r in active if r["id"] not in set(far_ids)]

    candidates = identify_levels(window, symbol, config)
    tol = eps * REFRESH_MATCH_EPS_MULT
    max_count = int(config.get("levels", "max_active_levels_per_symbol"))
    fresh = []
    for c in candidates:
        if max_dist > 0 and abs(c.price - price) > max_dist:
            continue
        if any(r["level_type"] == c.level_type and abs(r["price"] - c.price) <= tol for r in active):
            continue
        fresh.append((compute_strength(c, candidates, config, symbol), c))
    # Вставляємо лише найсильніші (решта однаково була б обрізана пруннінгом за лімітом кількості).
    fresh.sort(key=lambda sc_: sc_[0], reverse=True)
    for strength, c in fresh[:max_count]:
        store.insert_level(
            symbol=symbol, price=c.price, level_type=c.level_type,
            strength=strength,
            touches=len(c.touch_indices), false_breakouts=c.false_breakouts,
            is_paranormal=c.is_paranormal,
            first_touch_time=c.touch_times[0], last_touch_time=c.touch_times[-1],
        )
        stats["inserted"] += 1

    _apply_pruning(symbol, config, store, last.bar_time_raw)
    return stats


def update_on_new_h1_bar(
    bars_history: list[Bar], symbol: str, config: AppConfig, store: StateStore,
    logger: Optional[PipelineLogger] = None,
) -> None:
    """Інкремент (п. 19.4): лише перевірка нового бару (останній елемент
    bars_history) відносно вже існуючих active_levels + пруннінг. Нових
    рівнів не створює."""
    if not bars_history:
        return
    new_index = len(bars_history) - 1
    bar = bars_history[new_index]
    sc = config.symbol(symbol)
    eps = sc.price_delta(config.get("levels", "eps_points"))
    w = config.get("levels", "strength_weights")
    paranormal_mult = config.get("levels", "paranormal_bar_mult")

    active_rows = store.get_active_levels(symbol)
    paranormal_now = is_paranormal_bar(bars_history, new_index, paranormal_mult)
    touched: list[tuple[int, float, float]] = []   # (level_id, level_price, distance)

    for row in active_rows:
        level_price = row["price"]
        level_type = row["level_type"]
        extreme = bar.high if level_type == "resistance" else bar.low
        if abs(extreme - level_price) <= eps:
            touched.append((row["id"], level_price, abs(extreme - level_price)))
            new_strength = row["strength"] + w["touches"]
            store.update_level_touch(
                row["id"], touches_delta=1, false_breakouts_delta=0,
                strength=new_strength, last_touch_time=bar.bar_time_raw,
            )

    if logger:
        # п. 6.1: РІВНО ОДИН запис Модуля 2 на H1-бар, скільки б рівнів не зачепилось.
        if touched:
            logger.log(
                symbol=symbol, tf="H1", bar_time=bar.bar_time_raw, module=2, module_name="level_engine",
                checks=[
                    Check("touched_levels_count", len(touched), ">= 1", True),
                    Check("min_touch_distance", min(t[2] for t in touched), f"<= {eps}", True),
                ],
                result="passed", next_module=3,
                extra={"level_ids": [t[0] for t in touched], "level_prices": [t[1] for t in touched],
                       "is_paranormal": paranormal_now},
            )
        else:
            logger.log(
                symbol=symbol, tf="H1", bar_time=bar.bar_time_raw, module=2, module_name="level_engine",
                checks=[Check("touched_active_level", False, "any active level within eps", False)],
                result="skipped", reason="new H1 bar touched no active level",
                extra={"is_paranormal": paranormal_now},
            )

    _apply_pruning(symbol, config, store, bar.bar_time_raw)

    # Періодична реконсиляція рівнів (див. refresh_levels). 0/відсутньо = вимкнено (поведінка до Етапу 6).
    every = int(config.get("levels", "refresh_every_h1_bars", default=0) or 0)
    if every > 0 and (len(bars_history) % every == 0 or not store.get_active_levels(symbol)):
        refresh_levels(bars_history, symbol, config, store)


def record_false_breakout(
    level_id: int, level_strength: float, bar_time: str, symbol: str, config: AppConfig, store: StateStore,
) -> None:
    """Викликається Модулем 3 (pattern_classifier), коли на M15 підтверджено
    false_breakout на цьому H1-рівні. FB(L) належить до σ(L) (11.1.3), але
    сама класифікація хибного пробою — відповідальність Модуля 3, не цього."""
    w = config.get("levels", "strength_weights")
    new_strength = level_strength + w["false_breakouts"]
    store.update_level_touch(
        level_id, touches_delta=0, false_breakouts_delta=1,
        strength=new_strength, last_touch_time=bar_time,
    )
