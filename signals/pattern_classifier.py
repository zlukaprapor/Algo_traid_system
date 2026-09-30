"""
Модуль 3 — signals/pattern_classifier.py

Частина 1 (11.2) — прогнозні ознаки підходу до рівня (approach_bias).
Частина 2 (11.3) — класифікація патерну: breakout / rebound /
false_breakout_{1bar,2bar,nbar}, з tie-break при конкуруючих кандидатах
(11.3.6).

Працює на M15, проти активних H1-рівнів (п. 1.1 — M15-рівні окремо не
будуються). "Дотик" тут — та сама умова 11.1.1 (|extreme_i - L| ≤ ε),
але перевірена на M15-барі проти H1-рівня.

Формули використовують позначення з п. 11.0/11.2/11.3, симетрично для
resistance/support: для resistance "за рівнем" = вище L, для support —
нижче L. Увесь модуль написаний для resistance і дзеркалить умови для
support через helper-функції _extreme()/_beyond(), а не дублюванням коду.

Порядок перевірки типів патерну на одному дотику — [Інженерне рішення]:
іде за порядком означень у ТЗ (11.3.1 → 11.3.5): breakout, rebound,
false_breakout_1bar, false_breakout_2bar, false_breakout_nbar. Формули
11.3.2 (H_i≤L+ε) і 11.3.3 (H_i>L) формально перетинаються в смузі
(L, L+ε] — цей порядок пріоритету і є способом вирішення перетину,
задокументованим тут явно (аналог до 11.3.6, але для одного рівня).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from config.symbol_configs import AppConfig
from data.loader import Bar
from levels.level_engine import AVG_BAR_SIZE_WINDOW, average_bar_size, bar_size
from state.store import StateStore
from utils.pipeline_log import Check, PipelineLogger

LevelType = Literal["support", "resistance"]
SignalType = Literal[
    "breakout", "rebound", "false_breakout_1bar", "false_breakout_2bar", "false_breakout_nbar",
]
ApproachBias = Literal["breakout_likely", "rebound_likely", "neutral"]

# Пріоритет надійності сигналу за спаданням (11.3.6, п.2) — використовується
# і для tie-break між рівнями, і як довідкове ранжування сигналів.
SIGNAL_RELIABILITY_RANK = {
    "false_breakout_2bar": 0,
    "false_breakout_nbar": 1,
    "breakout": 2,
    "rebound": 2,
    "false_breakout_1bar": 3,
}

REBOUND_STAGES = ["BSU", "BPU1", "BPU2"]


@dataclass(frozen=True)
class ActiveLevel:
    """Легка проекція рядка `active_levels` (state/store.py) для
    Модулів 3+ — щоб не тягнути sqlite3.Row по всьому пайплайну."""
    id: int
    price: float
    level_type: LevelType
    strength: float

    @classmethod
    def from_row(cls, row) -> "ActiveLevel":
        return cls(id=row["id"], price=row["price"], level_type=row["level_type"], strength=row["strength"])


def _extreme(bar: Bar, level_type: LevelType) -> float:
    return bar.high if level_type == "resistance" else bar.low


def _within_tolerance(extreme: float, level_price: float, eps: float, level_type: LevelType) -> bool:
    """H_i <= L+ε (resistance) / L_i >= L-ε (support) — рівень НЕ пробитий за межі толерансу."""
    if level_type == "resistance":
        return extreme <= level_price + eps
    return extreme >= level_price - eps


def _beyond_bare(price: float, level_price: float, level_type: LevelType) -> bool:
    """Строго за рівнем без толерансу ε — для формул false_breakout_* (11.3.3-5),
    які в ТЗ явно написані через голе L, не L±ε."""
    if level_type == "resistance":
        return price > level_price
    return price < level_price


def _beyond_eps(price: float, level_price: float, eps: float, level_type: LevelType) -> bool:
    """За рівнем з запасом ε — для breakout (11.3.1: C_i > L+ε)."""
    if level_type == "resistance":
        return price > level_price + eps
    return price < level_price - eps


def _broke_toward_level(close_i: float, close_next: float, level_type: LevelType) -> bool:
    """Для rebound: C_{i+1} < C_i (resistance) / C_{i+1} > C_i (support) —
    ціна пішла назад від рівня."""
    if level_type == "resistance":
        return close_next < close_i
    return close_next > close_i


def _direction_for(level_type: LevelType, family: Literal["breakout", "reversal"]) -> int:
    """d ∈ {+1, -1}. breakout при resistance -> long; rebound/false_breakout
    завжди трактуються як розворот від рівня (reversal)."""
    if family == "breakout":
        return 1 if level_type == "resistance" else -1
    return -1 if level_type == "resistance" else 1


# ---------------------------------------------------------------------
# Частина 1 — approach_bias (11.2)
# ---------------------------------------------------------------------

def compute_approach_bias(
    bars: list[Bar], i: int, level_price: float, level_type: LevelType, eps: float,
    m: int = AVG_BAR_SIZE_WINDOW,
) -> ApproachBias:
    """Вхід: бари i-2, i-1, i (останні 2-3 бари M15 перед дотиком рівня)."""
    if i < 2:
        return "neutral"
    c_i, c_im1, c_im2 = bars[i].close, bars[i - 1].close, bars[i - 2].close
    d_i = abs(level_price - c_i)
    d_im1 = abs(level_price - c_im1)
    d_im2 = abs(level_price - c_im2)

    # 11.2.1 Поджаття (squeeze)
    if d_i < d_im1 < d_im2:
        return "breakout_likely"

    # 11.2.2 Вирівнювання (leveling)
    if level_type == "resistance":
        leveling = c_i <= c_im1 and bars[i].high <= level_price + eps
    else:
        leveling = c_i >= c_im1 and bars[i].low >= level_price - eps
    if leveling:
        return "rebound_likely"

    # 11.2.3 Підхід високими барами
    if bar_size(bars[i]) > average_bar_size(bars, i, m):
        return "rebound_likely"

    return "neutral"


# ---------------------------------------------------------------------
# Частина 2 — класифікація патерну (11.3)
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class PatternCandidate:
    level_id: int
    level_price: float
    level_type: LevelType
    signal_type: SignalType
    direction: int                 # +1 long / -1 short
    touch_index: int                # індекс бару-дотику i у переданому bars
    signal_index: int               # індекс бару, на якому патерн підтвердився
    bar_time: str                   # bar_time_raw бару підтвердження — йде далі в пайплайн
    approach_bias: ApproachBias = "neutral"
    nbar_n: Optional[int] = None    # метадані для false_breakout_nbar


class RebindResult:
    CONFIRMED = "confirmed"
    RESET = "reset"
    EXHAUSTED = "exhausted"
    PENDING = "pending"
    NOT_APPLICABLE = "not_applicable"


def _evaluate_rebound(
    store: StateStore, symbol: str, level_id: int, level_price: float, level_type: LevelType,
    bars: list[Bar], i: int, eps: float,
) -> tuple[str, Optional[str]]:
    """11.3.2, з прогресом БСУ->БПУ1->БПУ2 у StateStore [Інженерне рішення
    щодо формалізації автомата станів — ТЗ фіксує лише, що прогрес
    персистентний і що зламана модель чекає новий БПУ, без точної к-ті
    дозволених повторних спроб; тут ліміт — до БПУ2, далі 'exhausted'."""
    bar_i = bars[i]
    if not _within_tolerance(_extreme(bar_i, level_type), level_price, eps, level_type):
        return RebindResult.NOT_APPLICABLE, None
    if i + 1 >= len(bars):
        return RebindResult.PENDING, None

    close_i, close_next = bar_i.close, bars[i + 1].close
    if _broke_toward_level(close_i, close_next, level_type):
        stage = store.get_rebound_stage(symbol, level_id) or "BSU"
        return RebindResult.CONFIRMED, stage

    # "злам моделі" — ні пробою, ні розвороту. Сам факт атаки (бар i) вже
    # є БСУ (базовий сетап) — це не окремий персистований стан, а вихідна
    # точка відліку. Перший же злам просуває БСУ -> БПУ1, тому за
    # відсутності збереженого прогресу стартуємо відлік ЯКЩО ВІН БУВ БИ
    # "BSU" (а не з індексу 0 наново).
    current = store.get_rebound_stage(symbol, level_id) or "BSU"
    try:
        next_idx = RESET_ORDER.index(current) + 1
    except ValueError:
        next_idx = 0
    if next_idx >= len(RESET_ORDER):
        # вичерпали БПУ2 без розвороту -> прогрес скидається, потрібна
        # цілком нова атака (докстрінг класу)
        store.set_rebound_stage(symbol, level_id, "BSU", bars[i + 1].bar_time_raw)
        return RebindResult.EXHAUSTED, None
    next_stage = RESET_ORDER[next_idx]
    store.set_rebound_stage(symbol, level_id, next_stage, bars[i + 1].bar_time_raw)
    return RebindResult.RESET, next_stage


RESET_ORDER = REBOUND_STAGES  # ["BSU", "BPU1", "BPU2"]


PROXIMITY_AVG_BAR_WINDOW = 20   # [Інженерне рішення, калібрується] вікно середнього розміру бару для гейта близькості


def is_bar_near_level(bars: list[Bar], i: int, level_price: float, eps: float, mult: float) -> bool:
    """Гейт близькості [Інженерне рішення]: бар i «атакує» рівень, якщо відстань від його
    діапазону [low, high] до рівня <= mult * (середній розмір попередніх барів), але не менше eps.
    Без цього формули 11.3.x (буквально) спрацьовують і для рівнів за сотні пунктів від ціни:
    'H_i <= L+ε' тривіально істинне під далеким resistance, що (а) генерує кандидатів з нереальним
    entry, (б) зсуває БСУ->БПУ прогрес далеких рівнів, (в) робить бектест O(бари x рівні).
    mult <= 0 вимикає гейт (буквальна поведінка ТЗ)."""
    if mult <= 0:
        return True
    bar = bars[i]
    if bar.low <= level_price <= bar.high:
        return True
    dist = min(abs(bar.low - level_price), abs(bar.high - level_price))
    lo = max(0, i - PROXIMITY_AVG_BAR_WINDOW)
    if i > lo:
        avg = sum(b.high - b.low for b in bars[lo:i]) / (i - lo)
    else:
        avg = bar.high - bar.low
    return dist <= max(mult * avg, eps)


def classify_pattern(
    bars: list[Bar], i: int, level_id: int, level_price: float, level_type: LevelType,
    eps: float, config: AppConfig, store: StateStore, symbol: str,
    max_nbar: Optional[int] = None,
) -> Optional[PatternCandidate]:
    """Бар i — бар дотику/атаки рівня. Повертає кандидата сигналу без
    підтвердження (Модуль 4 підтверджує окремо), або None якщо ще
    недостатньо барів для висновку чи дотик не дав патерну."""
    if max_nbar is None:
        max_nbar = 5  # [Інженерне рішення] верхня межа пошуку false_breakout_nbar, не задана явно в ТЗ

    bar_i = bars[i]
    close_i = bar_i.close

    if not is_bar_near_level(bars, i, level_price, eps, float(config.get("signals", "proximity_avg_bar_mult", default=2.0))):
        return None   # бар далеко від рівня — це не атака (гейт близькості, див. is_bar_near_level)

    # 11.3.1 Breakout / 11.3.4-5 false_breakout_2bar/nbar — формально
    # перетинаються: "C_i>L+ε AND C_{i+1}>L" (breakout) є частковим випадком
    # "тримається n>=2 барів" (nbar-заготовка). [Інженерне рішення]:
    # відповідно до пріоритету 11.3.6.2 (2bar > nbar > breakout), не
    # фіналізуємо breakout одразу на 2 барах, якщо в межах ВЖЕ наявних
    # барів видно подальше утримання — скануємо вперед (до max_nbar) і
    # перевіряємо, чи трапляється розворот у даних, які вже маємо. Якщо
    # дані закінчуються раніше (в реальному часі просто ще немає
    # наступного бару) або утримання пережило все вікно — це genuine
    # breakout, підтверджений на барі i+1 per 11.3.1.
    if _beyond_eps(close_i, level_price, eps, level_type):
        if i + 1 >= len(bars):
            return None  # навіть мінімальної пари барів для 11.3.1 ще немає

        n = 0
        j = i
        while j < len(bars) and n < max_nbar and _beyond_bare(bars[j].close, level_price, level_type):
            n += 1
            j += 1

        if j >= len(bars) or n >= max_nbar:
            # дані закінчились або утримання пережило все вікно нагляду ->
            # на цей момент немає підстав вважати інакше, ніж genuine
            # breakout, підтверджений per 11.3.1 на барі i+1
            return PatternCandidate(
                level_id=level_id, level_price=level_price, level_type=level_type,
                signal_type="breakout", direction=_direction_for(level_type, "breakout"),
                touch_index=i, signal_index=i + 1, bar_time=bars[i + 1].bar_time_raw,
            )

        # bars[j] більше не "за рівнем" -> розворот стався на барі j = i+n
        if n == 1:
            return PatternCandidate(
                level_id=level_id, level_price=level_price, level_type=level_type,
                signal_type="false_breakout_2bar", direction=_direction_for(level_type, "reversal"),
                touch_index=i, signal_index=j, bar_time=bars[j].bar_time_raw,
            )
        return PatternCandidate(
            level_id=level_id, level_price=level_price, level_type=level_type,
            signal_type="false_breakout_nbar", direction=_direction_for(level_type, "reversal"),
            touch_index=i, signal_index=j, bar_time=bars[j].bar_time_raw,
            nbar_n=n,
        )

    # 11.3.2 Rebound (і його БСУ->БПУ прогрес)
    if _within_tolerance(_extreme(bar_i, level_type), level_price, eps, level_type):
        status, stage = _evaluate_rebound(store, symbol, level_id, level_price, level_type, bars, i, eps)
        if status == RebindResult.CONFIRMED:
            return PatternCandidate(
                level_id=level_id, level_price=level_price, level_type=level_type,
                signal_type="rebound", direction=_direction_for(level_type, "reversal"),
                touch_index=i, signal_index=i + 1, bar_time=bars[i + 1].bar_time_raw,
            )
        return None  # PENDING / RESET / EXHAUSTED / NOT_APPLICABLE — сигналу зараз немає

    # 11.3.3 false_breakout_1bar: H_i > L AND C_i <= L (голий L, без ε)
    extreme_i = _extreme(bar_i, level_type)
    if _beyond_bare(extreme_i, level_price, level_type) and not _beyond_bare(close_i, level_price, level_type):
        return PatternCandidate(
            level_id=level_id, level_price=level_price, level_type=level_type,
            signal_type="false_breakout_1bar", direction=_direction_for(level_type, "reversal"),
            touch_index=i, signal_index=i, bar_time=bar_i.bar_time_raw,
        )

    return None


# ---------------------------------------------------------------------
# 11.3.6 — Tie-break конкуруючих кандидатів на одному барі M15
# ---------------------------------------------------------------------

@dataclass
class TieBreakResult:
    accepted: list[PatternCandidate]
    rejected: list[PatternCandidate]
    reason: Optional[str] = None


def resolve_tie_break(
    candidates: list[PatternCandidate], level_strengths: dict[int, float],
) -> TieBreakResult:
    """candidates — кандидати з РІЗНИХ рівнів на одному bar_time M15."""
    if len(candidates) <= 1:
        return TieBreakResult(accepted=list(candidates), rejected=[])

    max_strength = max(level_strengths[c.level_id] for c in candidates)
    top = [c for c in candidates if level_strengths[c.level_id] == max_strength]
    if len(top) == 1:
        return TieBreakResult(accepted=top, rejected=[c for c in candidates if c is not top[0]])

    best_rank = min(SIGNAL_RELIABILITY_RANK[c.signal_type] for c in top)
    best = [c for c in top if SIGNAL_RELIABILITY_RANK[c.signal_type] == best_rank]
    if len(best) == 1:
        return TieBreakResult(accepted=best, rejected=[c for c in candidates if c is not best[0]])

    return TieBreakResult(accepted=[], rejected=list(candidates), reason="ambiguous_candidates_same_bar")


def classify_with_tie_break(
    per_level_candidates: list[PatternCandidate], level_strengths: dict[int, float],
    logger: Optional[PipelineLogger] = None, symbol: str = "", tf: str = "M15",
) -> list[PatternCandidate]:
    """Групує кандидатів за bar_time, застосовує tie-break у межах кожної
    групи, логує відхилення неоднозначності (11.3.6, п.3)."""
    by_bar_time: dict[str, list[PatternCandidate]] = {}
    for c in per_level_candidates:
        by_bar_time.setdefault(c.bar_time, []).append(c)

    accepted: list[PatternCandidate] = []
    for bar_time, group in by_bar_time.items():
        result = resolve_tie_break(group, level_strengths)
        accepted.extend(result.accepted)
        if logger:
            if result.reason:
                logger.log(
                    symbol=symbol, tf=tf, bar_time=bar_time, module=3, module_name="pattern_classifier",
                    checks=[Check("competing_candidates", len(group), "<= 1 after tie-break", False)],
                    result="rejected", reason=result.reason,
                )
            elif result.accepted:
                log_pattern_winner(logger, symbol, tf, result.accepted[0], n_candidates=len(group))
    return accepted


def log_pattern_winner(
    logger: Optional[PipelineLogger], symbol: str, tf: str, winner: "PatternCandidate", n_candidates: int = 1,
) -> None:
    """Запис Модуля 3 для бару, на якому tie-break визначив переможця (п. 6.1)."""
    if not logger:
        return
    logger.log(
        symbol=symbol, tf=tf, bar_time=winner.bar_time, module=3, module_name="pattern_classifier",
        checks=[
            Check("competing_candidates", n_candidates, "<= 1 after tie-break", True),
            Check("approach_bias", winner.approach_bias, "n/a (informational)", True),
        ],
        result="passed", next_module=4,
        extra={"signal_type": winner.signal_type, "direction": winner.direction,
               "level_price": winner.level_price, "level_id": winner.level_id},
    )


def log_no_pattern(logger: Optional[PipelineLogger], symbol: str, tf: str, bar_time: str, n_levels_checked: int) -> None:
    """Запис Модуля 3 для бару без жодного кандидата — `skipped`, щоб у журналі
    не було мовчазної діри (п. 6.1). Викликає runner/бектест на кожен M15-бар."""
    if not logger:
        return
    logger.skip(
        symbol, tf, bar_time, 3, reason="no_pattern_candidate_on_bar",
        checks=[Check("pattern_candidates", 0, ">= 1", False)],
        extra={"levels_checked": n_levels_checked},
    )
