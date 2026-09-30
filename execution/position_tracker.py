"""
Модуль 10 (частина 3) — execution/position_tracker.py

Звірка виконання наказу (п. 4.1) і читання `{symbol}_status.json`: `PositionTracker`-логіка з дерева §9
основного ТЗ. Винесено з `execution/broker.py` (Етап 7.2); `broker` реекспортує ці імена, тож старі
імпорти `from execution.broker import reconcile_pending_acks, read_status_json, ...` працюють.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from config.symbol_configs import AppConfig
from state.store import StateStore
from utils.pipeline_log import Check, PipelineLogger


def status_json_path(mt5_files_dir: Path, symbol: str) -> Path:
    return mt5_files_dir / f"{symbol}_status.json"


def read_status_json(mt5_files_dir: Path, symbol: str) -> Optional[dict]:
    """Повертає розпарсений `_status.json` або None, якщо файла немає чи
    він зараз частково записаний/пошкоджений (EA пише його не атомарно,
    п. 0 контракту — тому тут м'яко ковтаємо JSONDecodeError, а не
    падаємо; наступний цикл звірки спробує ще раз)."""
    path = status_json_path(mt5_files_dir, symbol)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def is_ack_timed_out(order_written_at_iso: str, timeout_min: int, now: datetime) -> bool:
    return now - _parse_iso(order_written_at_iso) >= timedelta(minutes=timeout_min)


def _log_reconcile_event(logger: Optional[PipelineLogger], event: dict) -> None:
    """Окремий запис Модуля 10 на кожну подію звірки (п. 4.1 / 6.1): executed
    -> passed, presumed_rejected_by_ea -> rejected. `pending` подією не є
    (нічого не змінилось) — його не логуємо, інакше цикл кожні кілька секунд
    засмічував би журнал."""
    if not logger:
        return
    executed = event["status"] == "executed"
    extra = {"event": "order_ack", "ack_status": event["status"]}
    if "ticket" in event:
        extra["ticket"] = event["ticket"]
    if "fill_price" in event:
        extra["fill_price"] = event["fill_price"]
    logger.log(
        symbol=event["symbol"], tf="M15", bar_time=event["bar_time"], module=10, module_name="broker",
        checks=[Check("position_open_ack", executed, "position_open=true with ticket before timeout", executed)],
        result="passed" if executed else "rejected",
        reason=None if executed else event["reason"], extra=extra,
    )


def reconcile_pending_acks(
    store: StateStore, config: AppConfig, mt5_files_dir: Path, now: Optional[datetime] = None,
    logger: Optional[PipelineLogger] = None,
) -> list[dict]:
    """Крок 4.1: для кожного pending order_ack —
    (а) якщо `_status.json` символу вже показує `position_open: true`
        з `ticket` -> статус `executed`;
    (б) інакше, якщо вийшов `execution.order_ack_timeout_min` ->
        `presumed_rejected_by_ea` (лише ПРИПУЩЕННЯ — EA не повідомляє
        точної причини відмови, п. 4.1);
    (в) інакше — лишається `pending`, нічого не змінюємо.
    Повертає список подій звірки для логування (п. 6.1)."""
    now = now or datetime.now(timezone.utc)
    timeout_min = config.get("execution", "order_ack_timeout_min")
    events: list[dict] = []

    for row in store.get_pending_order_acks():
        symbol, bar_time = row["symbol"], row["bar_time"]
        status = read_status_json(mt5_files_dir, symbol)

        if status and status.get("position_open") is True and status.get("ticket"):
            store.resolve_order_ack(symbol, bar_time, "executed", ticket=int(status["ticket"]))
            event = {
                "symbol": symbol, "bar_time": bar_time, "status": "executed",
                "ticket": status["ticket"], "reason": "position_open_confirmed",
            }
            # Контракт EA (п. 0) ціни виконання не передає; якщо EA розширять
            # полем open_price — воно потрапить у лог і слідж-звіт (п. 6.4).
            if status.get("open_price") is not None:
                event["fill_price"] = status["open_price"]
            events.append(event)
            _log_reconcile_event(logger, event)
            continue

        if is_ack_timed_out(row["order_written_at"], timeout_min, now):
            store.resolve_order_ack(symbol, bar_time, "presumed_rejected_by_ea")
            event = {
                "symbol": symbol, "bar_time": bar_time, "status": "presumed_rejected_by_ea",
                "reason": "no ack within timeout",
            }
            events.append(event)
            _log_reconcile_event(logger, event)
        # інакше: pending, нічого не пишемо, чекаємо наступний цикл

    return events
