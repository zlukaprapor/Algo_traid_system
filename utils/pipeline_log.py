"""
utils/pipeline_log.py — спільний журнал рішень (п. 6).

Один запис на модуль на бар, у logs/pipeline_{date}.jsonl. Формат — рівно
як у п. 6.1 ТЗ. Усі модулі (2..10) пишуть через PipelineLogger, ніхто не
формує JSONL напряму — щоб config_version і структура полів були
гарантовано однакові.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

Result = Literal["passed", "rejected", "skipped"]


@dataclass
class Check:
    name: str
    value: Any
    threshold: str
    passed: bool

    def to_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "threshold": self.threshold, "passed": self.passed}


@dataclass
class PipelineLogger:
    logs_dir: Path
    config_version: str
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        self.logs_dir = Path(self.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _file_for(self, ts: datetime) -> Path:
        return self.logs_dir / f"pipeline_{ts.strftime('%Y-%m-%d')}.jsonl"

    def log(
        self,
        symbol: str,
        tf: str,
        bar_time: str,
        module: int | float,
        module_name: str,
        checks: list[Check],
        result: Result,
        reason: str | None = None,
        next_module: int | float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        record = {
            "ts": now.strftime("%Y.%m.%dT%H:%M"),
            "symbol": symbol,
            "tf": tf,
            "bar_time": bar_time,
            "module": module,
            "module_name": module_name,
            "config_version": self.config_version,
            "checks": [c.to_dict() for c in checks],
            "result": result,
            "reason": reason,
            "next_module": next_module if result != "rejected" else None,
        }
        if extra:
            record.update(extra)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with open(self._file_for(now), "a", encoding="utf-8") as f:
                f.write(line + "\n")
