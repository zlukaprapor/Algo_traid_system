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

# Єдиний реєстр номерів/назв модулів (п. 3 ТЗ) — щоб "мовчазні діри" (п. 6.1)
# закривались записами skipped з тими самими module/module_name, що й у
# "справжніх" записів модуля.
MODULE_NAMES: dict[float, str] = {
    2: "level_engine", 3: "pattern_classifier", 4: "confirmation",
    5: "entry_planner", 6: "stop_engine", 7: "trade_lifecycle",
    8: "probability", 9: "trade_manager", 9.5: "portfolio_risk",
    10: "decision_engine", 12: "session_filter",
}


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

    def skip(
        self, symbol: str, tf: str, bar_time: str, module: int | float, reason: str,
        module_name: str | None = None, next_module: int | float | None = None,
        checks: list[Check] | None = None, extra: dict[str, Any] | None = None,
    ) -> None:
        """Запис `result: "skipped"` з причиною (п. 6.1: немає мовчазних дір).
        module_name за замовчуванням береться з MODULE_NAMES."""
        self.log(
            symbol=symbol, tf=tf, bar_time=bar_time, module=module,
            module_name=module_name or MODULE_NAMES.get(module, f"module_{module}"),
            checks=checks or [], result="skipped", reason=reason,
            next_module=next_module, extra=extra,
        )

    def skip_modules(
        self, symbol: str, tf: str, bar_time: str, modules: list[int | float], reason: str,
    ) -> None:
        """Пише skipped для кількох модулів підряд — використовується, коли
        попередній крок відхилив сигнал і наступні модулі не запускались."""
        for m in modules:
            self.skip(symbol, tf, bar_time, m, reason)

