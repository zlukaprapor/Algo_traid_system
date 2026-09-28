"""
Модуль 12 — filters/session_filter.py [Архітектурне рішення]

Не генерувати сигнали для символу в завідомо тонкі години
(`sessions.<symbol>.block_windows`, п. 3.1/14). Приклад: GBPJPY в
азійську сесію. Час — у часі БРОКЕРА (той самий, що і в bar_time,
п. 1.2), без окремої конвертації.

EA перевіряє спред пост-фактум; цей фільтр запобігає генерації сигналу
заздалегідь, на стороні Python (14).
"""
from __future__ import annotations

from datetime import datetime, time
from typing import Optional

from config.symbol_configs import AppConfig
from utils.pipeline_log import Check, PipelineLogger

BAR_TIME_FMT = "%Y.%m.%dT%H:%M"


def _parse_window(window: str) -> tuple[time, time]:
    start_str, end_str = window.split("-")
    start = datetime.strptime(start_str.strip(), "%H:%M").time()
    end = datetime.strptime(end_str.strip(), "%H:%M").time()
    return start, end


def _time_in_window(t: time, start: time, end: time) -> bool:
    if start <= end:
        return start <= t < end
    return t >= start or t < end  # вікно перетинає північ (напр. 21:00-01:00)


def is_session_blocked(symbol: str, bar_time_raw: str, config: AppConfig) -> bool:
    """True, якщо bar_time потрапляє в одне з block_windows символу."""
    sessions_cfg = config.get("sessions", symbol, default={}) or {}
    block_windows = sessions_cfg.get("block_windows", [])
    if not block_windows:
        return False
    t = datetime.strptime(bar_time_raw, BAR_TIME_FMT).time()
    return any(_time_in_window(t, *_parse_window(w)) for w in block_windows)


def _matching_window(symbol: str, bar_time_raw: str, config: AppConfig) -> Optional[str]:
    sessions_cfg = config.get("sessions", symbol, default={}) or {}
    t = datetime.strptime(bar_time_raw, BAR_TIME_FMT).time()
    for w in sessions_cfg.get("block_windows", []):
        if _time_in_window(t, *_parse_window(w)):
            return w
    return None


def is_session_blocked_and_log(
    symbol: str, bar_time_raw: str, config: AppConfig, logger: Optional[PipelineLogger] = None,
) -> bool:
    """is_session_blocked() + рівно ОДИН запис Модуля 12 (п. 6.1/14):
    `skipped` з reason при блокуванні сесією, `passed` інакше."""
    window = _matching_window(symbol, bar_time_raw, config)
    blocked = window is not None
    if logger:
        check = Check("session_block_window", window, "bar_time outside sessions.<symbol>.block_windows", not blocked)
        if blocked:
            logger.skip(
                symbol, "M15", bar_time_raw, 12, reason=f"blocked_by_session_window {window}",
                checks=[check], next_module=10,
            )
        else:
            logger.log(
                symbol=symbol, tf="M15", bar_time=bar_time_raw, module=12, module_name="session_filter",
                checks=[check], result="passed", next_module=10,
            )
    return blocked

