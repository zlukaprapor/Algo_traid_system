"""
Модуль 1 — data/watcher.py

Стежить за 6 CSV у MQL5/Files, детектує новий бар, тригерить callback.
Поки без threading-обв'язки на символ (п. 19.3, 7) — той шар додається
в execution/runner.py, коли дійдемо до Модуля 10. Тут — сам механізм
детекції нового бару + debounce + обробка частково записаного файлу.

п. 19.5:
- реагує на зміну mtime, але не читає негайно — витримує "тиху паузу"
  (debounce_ms) без повторних змін файлу перед читанням
- якщо останній рядок невалідний — НЕ приймається як новий бар,
  наступний тик polling повторює спробу, без падіння процесу
- якщо невалідність повторюється > invalid_row_fail_after разів
  поспіль -> лог ERROR (тут: callback on_persistent_invalid)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from data.loader import Bar, CsvValidationError, load_csv


@dataclass
class WatchedFile:
    path: Path
    symbol: str
    timeframe: str
    expected_digits: int
    last_mtime: float = 0.0
    last_seen_mtime: float = 0.0   # для debounce: mtime, побачений на попередньому тику
    stable_since: Optional[float] = None
    last_bar_time_raw: Optional[str] = None
    consecutive_invalid: int = 0


class FileWatcher:
    def __init__(
        self,
        files: list[WatchedFile],
        broker_gmt_offset_hours: int,
        on_new_bar: Callable[[str, str, Bar], None],
        on_persistent_invalid: Callable[[str, str, str], None],
        poll_interval_sec: float = 1.0,
        debounce_ms: int = 800,
        invalid_row_fail_after: int = 5,
    ):
        self.files = {(f.symbol, f.timeframe): f for f in files}
        self.broker_gmt_offset_hours = broker_gmt_offset_hours
        self.on_new_bar = on_new_bar
        self.on_persistent_invalid = on_persistent_invalid
        self.poll_interval_sec = poll_interval_sec
        self.debounce_sec = debounce_ms / 1000.0
        self.invalid_row_fail_after = invalid_row_fail_after
        self._running = False

    def poll_once(self) -> None:
        """Один цикл перевірки всіх файлів. Викликається runner'ом у
        циклі (або з окремим потоком на символ — п. 19.3)."""
        now = time.time()
        for wf in self.files.values():
            self._check_file(wf, now)

    def run_forever(self) -> None:
        self._running = True
        while self._running:
            self.poll_once()
            time.sleep(self.poll_interval_sec)

    def stop(self) -> None:
        self._running = False

    def _check_file(self, wf: WatchedFile, now: float) -> None:
        if not wf.path.exists():
            return
        mtime = wf.path.stat().st_mtime

        if mtime != wf.last_seen_mtime:
            # файл щойно змінився — почати/скинути відлік "тихої паузи"
            wf.last_seen_mtime = mtime
            wf.stable_since = now
            return

        if wf.stable_since is None or (now - wf.stable_since) < self.debounce_sec:
            return  # ще не відстоявся debounce-вікно

        if mtime <= wf.last_mtime:
            return  # вже оброблено цю версію файлу

        try:
            bars = load_csv(
                wf.path,
                symbol=wf.symbol,
                timeframe=wf.timeframe,
                expected_digits=wf.expected_digits,
                broker_gmt_offset_hours=self.broker_gmt_offset_hours,
                validate_precision_on="last",
            )
        except CsvValidationError as exc:
            wf.consecutive_invalid += 1
            if wf.consecutive_invalid >= self.invalid_row_fail_after:
                self.on_persistent_invalid(wf.symbol, wf.timeframe, str(exc))
            return  # не падаємо, наступний тик повторить спробу

        wf.consecutive_invalid = 0
        wf.last_mtime = mtime

        if not bars:
            return
        newest = bars[-1]
        if newest.bar_time_raw != wf.last_bar_time_raw:
            wf.last_bar_time_raw = newest.bar_time_raw
            self.on_new_bar(wf.symbol, wf.timeframe, newest)
