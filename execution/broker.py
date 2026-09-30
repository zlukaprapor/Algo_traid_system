"""
Модуль 10 (частина 2) — execution/broker.py

Запис `{symbol}_order.csv` (атомарно: tmp-файл + rename, п. 4) і `submit_order`.
Читання `{symbol}_status.json` та звірка виконання з таймаутом (п. 4.1) живуть у
`execution/position_tracker.py` (Етап 7.2) і реекспортуються звідси для сумісності.

Дедуп по bar_time — на боці EA (п. 4: "не писати той самий bar_time
двічі" стосується EA-читача), тому тут ми не блокуємо повторний запис
для того самого bar_time на рівні файлу; ідемпотентність на рівні
ПРОЦЕСУ забезпечує `order_acks` (UNIQUE(symbol,bar_time), ON CONFLICT
DO NOTHING у state/store.py) — повторний виклик submit_order() для вже
відомого bar_time не заведе другий запис звірки.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from decision.decision_engine import Order
from state.store import StateStore
from execution.position_tracker import (  # noqa: F401  (реекспорт: сумісність зі старими імпортами)
    _log_reconcile_event, _parse_iso, is_ack_timed_out, read_status_json, reconcile_pending_acks,
    status_json_path,
)
from utils.pipeline_log import Check, PipelineLogger


def order_csv_path(mt5_files_dir: Path, symbol: str) -> Path:
    return mt5_files_dir / f"{symbol}_order.csv"


def write_order_csv(order: Order, mt5_files_dir: Path) -> Path:
    """Атомарний запис: пишемо у tmp поруч, потім os.replace (rename) —
    EA ніколи не побачить частково записаний файл (п. 4)."""
    path = order_csv_path(mt5_files_dir, order.symbol)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    content = Order.csv_header() + "\n" + order.to_csv_row() + "\n"
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def submit_order(
    order: Order, mt5_files_dir: Path, store: StateStore, logger: Optional[PipelineLogger] = None,
) -> Path:
    """Пише `_order.csv` і одразу фіксує `order_acks(pending)` для
    подальшої звірки (4.1). Порядок навмисний: якщо запис csv впаде,
    ми НЕ хочемо мати "pending" запис про наказ, якого EA ніколи не
    побачить."""
    try:
        path = write_order_csv(order, mt5_files_dir)
        store.record_order_written(order.symbol, order.bar_time, rr=float(order.rr))
    except Exception as exc:
        if logger:
            logger.log(
                symbol=order.symbol, tf="M15", bar_time=order.bar_time, module=10, module_name="broker",
                checks=[Check("order_csv_written", False, "atomic write ok", False)],
                result="rejected", reason=f"submit_failed: {type(exc).__name__}: {exc}",
                extra={"event": "submit_order"},
            )
        raise
    if logger:
        logger.log(
            symbol=order.symbol, tf="M15", bar_time=order.bar_time, module=10, module_name="broker",
            checks=[
                Check("order_csv_written", str(path), "atomic tmp+rename", True),
                Check("order_ack_recorded", "pending", "order_acks(symbol, bar_time) = pending", True),
            ],
            result="passed",
            extra={
                "event": "submit_order", "direction": order.direction, "entry_price": order.entry_price,
                "stop_loss": order.stop_loss, "take_profit": order.take_profit, "rr": order.rr,
                "signal_type": order.signal_type, "ml_probability": order.ml_probability,
            },
        )
    return path
