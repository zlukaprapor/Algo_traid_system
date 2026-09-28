import time
from pathlib import Path

import pytest

from data.loader import (
    Bar, CsvValidationError, load_csv, parse_bar_time, validate_price_precision,
)
from data.watcher import FileWatcher, WatchedFile

FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_parse_bar_time_roundtrip_string_preserved():
    dt = parse_bar_time("2026.09.17T17:00", broker_gmt_offset_hours=2)
    assert dt.hour == 17 and dt.year == 2026


def test_parse_bar_time_rejects_bad_format():
    with pytest.raises(CsvValidationError):
        parse_bar_time("17-09-2026 17:00", broker_gmt_offset_hours=2)


def test_load_csv_real_sample_from_spec():
    bars = load_csv(
        FIXTURES / "EURUSD_H1_sample.csv",
        symbol="EURUSD", timeframe="H1", expected_digits=5,
        broker_gmt_offset_hours=2,
    )
    assert len(bars) == 4
    last = bars[-1]
    # bar_time_raw передається наскрізь, рядком, без конвертації (п. 1.2)
    assert last.bar_time_raw == "2026.09.17T17:00"
    assert last.open == 1.14887
    assert last.high == 1.14979
    assert last.close == 1.14861
    assert last.tick_volume == 11437


def test_load_csv_sorted_chronologically():
    bars = load_csv(
        FIXTURES / "EURUSD_H1_sample.csv",
        symbol="EURUSD", timeframe="H1", expected_digits=5,
        broker_gmt_offset_hours=2,
    )
    times = [b.bar_time_dt for b in bars]
    assert times == sorted(times)


def test_digits_mismatch_fails_fast():
    # digits=3 навмисно неправильний для EURUSD (реальний зразок 5-значний)
    with pytest.raises(CsvValidationError):
        load_csv(
            FIXTURES / "EURUSD_H1_sample.csv",
            symbol="EURUSD", timeframe="H1", expected_digits=3,
            broker_gmt_offset_hours=2,
        )


def test_validate_price_precision_direct():
    row = {"open": "1.14887", "high": "1.14979", "low": "1.14851", "close": "1.14861"}
    validate_price_precision(row, expected_digits=5, symbol="EURUSD")
    with pytest.raises(CsvValidationError):
        validate_price_precision(row, expected_digits=2, symbol="EURUSD")


def test_dedup_keeps_last_write_for_same_bar_time(tmp_path):
    p = tmp_path / "EURUSD_H1.csv"
    p.write_text(
        "datetime,open,high,low,close,tick_volume,spread,real_volume\n"
        "2026.09.17T17:00,1.14887,1.14979,1.14851,1.14861,11437,0,0\n"
        "2026.09.17T17:00,1.14887,1.14979,1.14851,1.14899,11500,0,0\n"
    )
    bars = load_csv(p, symbol="EURUSD", timeframe="H1", expected_digits=5, broker_gmt_offset_hours=2)
    assert len(bars) == 1
    assert bars[0].close == 1.14899  # останній запис перемагає


def test_watcher_debounce_and_new_bar_callback(tmp_path):
    p = tmp_path / "EURUSD_H1.csv"
    p.write_text(
        "datetime,open,high,low,close,tick_volume,spread,real_volume\n"
        "2026.09.17T17:00,1.14887,1.14979,1.14851,1.14861,11437,0,0\n"
    )
    seen: list[Bar] = []
    invalids: list[tuple] = []

    wf = WatchedFile(path=p, symbol="EURUSD", timeframe="H1", expected_digits=5)
    watcher = FileWatcher(
        files=[wf],
        broker_gmt_offset_hours=2,
        on_new_bar=lambda sym, tf, bar: seen.append(bar),
        on_persistent_invalid=lambda sym, tf, reason: invalids.append((sym, tf, reason)),
        debounce_ms=50,
    )

    watcher.poll_once()          # перший тик — лише фіксує mtime, ще не стабільно
    assert seen == []
    time.sleep(0.06)
    watcher.poll_once()          # debounce минув, mtime не змінювався -> читає
    assert len(seen) == 1
    assert seen[0].bar_time_raw == "2026.09.17T17:00"

    watcher.poll_once()          # без змін файлу -> без повторного callback
    assert len(seen) == 1


def test_watcher_persistent_invalid_after_threshold(tmp_path):
    p = tmp_path / "EURUSD_H1.csv"
    p.write_text("not,a,valid,header\nrow\n")
    invalids = []
    wf = WatchedFile(path=p, symbol="EURUSD", timeframe="H1", expected_digits=5)
    watcher = FileWatcher(
        files=[wf],
        broker_gmt_offset_hours=2,
        on_new_bar=lambda *a: None,
        on_persistent_invalid=lambda *a: invalids.append(a),
        debounce_ms=1,
        invalid_row_fail_after=3,
    )
    watcher.poll_once()
    time.sleep(0.01)
    for _ in range(3):
        # mtime не змінюється між спробами -> mtime <= last_mtime рано поверне;
        # тому імітуємо повторні спроби форсуючи stable_since назад у часі
        wf.stable_since = 0
        watcher.poll_once()
    assert len(invalids) >= 1
