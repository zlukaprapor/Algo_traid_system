"""
Модуль 1 — data/loader.py

Читання 6 CSV ({symbol}_{TF}.csv), парсинг bar_time, дедуп/валідація OHLC.

Ключові рішення з ТЗ:
- п. 1: header=0 завжди (заголовок першим рядком), без евристики.
- п. 1.2: bar_time ніколи не конвертується — зберігається рядком
  (bar_time_raw) наскрізь до _order.csv. Для внутрішньої аналітики
  окремо парситься datetime з broker_gmt_offset_hours (bar_time_dt).
- п. 19.1: fail-fast, якщо фактична кількість знаків після коми в
  open/high/low/close не збігається з конфігурованим `digits` символу.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = [
    "datetime", "open", "high", "low", "close",
    "tick_volume", "spread", "real_volume",
]

# приклад: 2026.09.17T17:00 або 2000.01.03T00:00
_BAR_TIME_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}T\d{2}:\d{2}$")


class CsvValidationError(Exception):
    """Fail-fast помилка формату/точності вхідного CSV (п. 19.1, 19.5)."""


@dataclass(frozen=True)
class Bar:
    symbol: str
    timeframe: str
    bar_time_raw: str          # рядок наскрізь, як з CSV — саме це йде в _order.csv
    bar_time_dt: datetime      # похідне поле для аналітики, ніколи не йде в _order.csv
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    spread: int
    real_volume: int


def parse_bar_time(raw: str, broker_gmt_offset_hours: int) -> datetime:
    """Парсить bar_time у datetime з офсетом брокера — лише для аналітики
    (ATR daily boundary, сесія/день тижня, вирівнювання H1<->M15).
    Ніколи не використовується для запису назад у _order.csv (п. 1.2)."""
    if not _BAR_TIME_RE.match(raw):
        raise CsvValidationError(f"Некоректний формат bar_time: '{raw}' (очікується YYYY.MM.DDTHH:MM)")
    naive = datetime.strptime(raw, "%Y.%m.%dT%H:%M")
    tz = timezone(timedelta(hours=broker_gmt_offset_hours))
    return naive.replace(tzinfo=tz)


def _count_decimals(value: str) -> int:
    value = value.strip()
    if "." not in value:
        return 0
    return len(value.split(".", 1)[1])


def validate_price_precision(row: dict, expected_digits: int, symbol: str) -> None:
    """п. 19.1 — розбіжність точності означає неправильний point_size/digits
    у конфізі, який тихо ламає ВСІ обчислення на пунктах. Fail-fast, не
    мовчазна адаптація."""
    for col in ("open", "high", "low", "close"):
        raw_str = str(row[col])
        actual = _count_decimals(raw_str)
        if actual != expected_digits:
            raise CsvValidationError(
                f"{symbol}: колонка '{col}'='{raw_str}' має {actual} знаків після коми, "
                f"очікується {expected_digits} (перевір symbols.{symbol}.digits у settings.yaml)"
            )


def load_csv(
    path: Path | str,
    symbol: str,
    timeframe: str,
    expected_digits: int,
    broker_gmt_offset_hours: int,
    validate_precision_on: str = "last",  # "last" | "all" | "none"
) -> list[Bar]:
    """Завантажує весь файл {symbol}_{TF}.csv у список Bar, у хронологічному
    порядку, з дедупом по bar_time_raw (останній запис перемагає — на
    випадок перезапису EA)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не знайдено: {path}")

    df = pd.read_csv(path, header=0, dtype=str)  # dtype=str — щоб рахувати знаки після коми точно
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise CsvValidationError(f"{path.name}: відсутні колонки {missing_cols}, знайдено {list(df.columns)}")
    df = df[EXPECTED_COLUMNS]

    if validate_precision_on == "all":
        rows_to_check = df.to_dict("records")
    elif validate_precision_on == "last" and len(df) > 0:
        rows_to_check = [df.iloc[-1].to_dict()]
    else:
        rows_to_check = []
    for row in rows_to_check:
        validate_price_precision(row, expected_digits, symbol)

    bars_by_time: dict[str, Bar] = {}
    for row in df.to_dict("records"):
        bar_time_raw = row["datetime"].strip()
        bar_time_dt = parse_bar_time(bar_time_raw, broker_gmt_offset_hours)
        bar = Bar(
            symbol=symbol,
            timeframe=timeframe,
            bar_time_raw=bar_time_raw,
            bar_time_dt=bar_time_dt,
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            tick_volume=int(float(row["tick_volume"])),
            spread=int(float(row["spread"])),
            real_volume=int(float(row["real_volume"])),
        )
        _validate_ohlc(bar)
        bars_by_time[bar_time_raw] = bar  # дедуп: останній запис перемагає

    ordered = sorted(bars_by_time.values(), key=lambda b: b.bar_time_dt)
    return ordered


def _validate_ohlc(bar: Bar) -> None:
    if not (bar.low <= bar.open <= bar.high and bar.low <= bar.close <= bar.high):
        raise CsvValidationError(
            f"{bar.symbol}/{bar.timeframe} {bar.bar_time_raw}: некоректний OHLC "
            f"(O={bar.open} H={bar.high} L={bar.low} C={bar.close})"
        )
    if bar.low > bar.high:
        raise CsvValidationError(f"{bar.symbol}/{bar.timeframe} {bar.bar_time_raw}: low > high")


def csv_filename(symbol: str, timeframe: str) -> str:
    return f"{symbol}_{timeframe}.csv"
