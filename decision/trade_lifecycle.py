"""
Модуль 7 — decision/trade_lifecycle.py

Time-stop/дедлайн угоди за `max_bars` (п. 3, таблиця модулів). Формули
в ТЗ немає — сама наявність модуля й параметра `max_bars` заявлена
явно, точне число — ні. `trade_lifecycle.max_bars_open` у settings.yaml
[Інженерне рішення], калібрується (п. 13.2).

Це — чиста арифметика дедлайну (для бектесту й для дашборду "скільки
лишилось"), а не примусове закриття позиції: сам форс-вихід по
досягненню дедлайну — відповідальність execution/broker.py (бектест,
Модуль 11) чи EA (live), які цей модуль ще не реалізує.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from config.symbol_configs import AppConfig

BAR_TIME_FMT = "%Y.%m.%dT%H:%M"
M15_MINUTES = 15


def _parse(bar_time_raw: str) -> datetime:
    return datetime.strptime(bar_time_raw, BAR_TIME_FMT)


def _format(dt: datetime) -> str:
    return dt.strftime(BAR_TIME_FMT)


@dataclass(frozen=True)
class TradeDeadline:
    entry_bar_time: str
    deadline_bar_time: str
    max_bars: int


def compute_deadline(entry_bar_time: str, config: AppConfig) -> TradeDeadline:
    """Дедлайн = час входу + max_bars_open * 15 хв (M15)."""
    max_bars = config.get("trade_lifecycle", "max_bars_open")
    entry_dt = _parse(entry_bar_time)
    deadline_dt = entry_dt + timedelta(minutes=M15_MINUTES * max_bars)
    return TradeDeadline(
        entry_bar_time=entry_bar_time,
        deadline_bar_time=_format(deadline_dt),
        max_bars=max_bars,
    )


def is_expired(current_bar_time: str, deadline: TradeDeadline) -> bool:
    """True, якщо поточний бар досяг або пройшов дедлайн угоди."""
    return _parse(current_bar_time) >= _parse(deadline.deadline_bar_time)


def bars_remaining(current_bar_time: str, deadline: TradeDeadline) -> int:
    """Скільки повних M15-барів лишилось до дедлайну (для дашборду);
    від'ємне значення — угода вже прострочена."""
    delta = _parse(deadline.deadline_bar_time) - _parse(current_bar_time)
    return int(delta.total_seconds() // (M15_MINUTES * 60))
