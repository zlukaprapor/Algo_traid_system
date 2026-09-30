"""Етап 3 (дашборд) — димові тести через streamlit.testing.AppTest (раніше дашборд ніколи не запускався).

Перевіряємо: (а) усі 5 сторінок відкриваються на ПОРОЖНІХ даних (перший запуск системи) без винятків;
(б) сторінки працюють на наповнених артефактах (CSV, status.json, pipeline_*.jsonl, SQLite);
(в) кнопки «Керування» реально пишуть прапорці в SQLite.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "dashboard" / "app.py")
PAGES = ["Огляд", "Графік", "Журнал рішень", "Ризик/PnL", "Керування"]


@pytest.fixture(autouse=True)
def _cwd_and_path(monkeypatch):
    monkeypatch.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def _open(tmp_path, monkeypatch) -> AppTest:
    monkeypatch.setenv("MT5_FILES_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    at.text_input(key="cfg_db_path").set_value(str(tmp_path / "state.db"))
    at.text_input(key="cfg_logs_dir").set_value(str(tmp_path / "logs"))
    return at


def _goto(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio(key="page").set_value(page)
    return at.run()


def _assert_clean(at: AppTest, page: str) -> None:
    assert not at.exception, f"{page}: {[str(e.value)[:300] for e in at.exception]}"


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_on_empty_data(tmp_path, monkeypatch, page):
    at = _open(tmp_path, monkeypatch)
    _assert_clean(at, "старт")
    _goto(at, page)
    _assert_clean(at, page)


def _write_csv(path: Path, step_min: int, n: int, base: float = 1.1000) -> None:
    lines = ["datetime,open,high,low,close,tick_volume,spread,real_volume"]
    t = datetime(2026, 9, 1)
    px = base
    for k in range(n):
        o, c = px, px + (0.0003 if k % 2 else -0.0002)
        lines.append(f"{(t + timedelta(minutes=step_min * k)).strftime('%Y.%m.%dT%H:%M')},"
                     f"{o:.5f},{max(o, c) + 0.0002:.5f},{min(o, c) - 0.0002:.5f},{c:.5f},100,1,0")
        px = c
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _populate(tmp_path: Path) -> None:
    from decision.decision_engine import Order  # noqa: F401  (перевірка, що модуль імпортується)
    from state.store import StateStore
    from utils.pipeline_log import Check, PipelineLogger

    for sym in ("EURUSD", "GBPJPY", "XAUUSD"):
        _write_csv(tmp_path / f"{sym}_M15.csv", 15, 300)
        _write_csv(tmp_path / f"{sym}_H1.csv", 60, 120)
    (tmp_path / "EURUSD_status.json").write_text(json.dumps(
        {"symbol": "EURUSD", "position_open": True, "ticket": 1, "opened_at": "2026.09.17 17:15:03",
         "updated_at": "2026.09.17 17:20:03"}), encoding="utf-8")

    store = StateStore(tmp_path / "state.db")
    store.insert_level("EURUSD", 1.1050, "resistance", 5.0, 4, 1, False, "2026.09.01T10:00", "2026.09.10T10:00")
    store.insert_level("EURUSD", 1.0950, "support", 3.0, 3, 0, True, "2026.09.01T10:00", "2026.09.10T10:00")
    store.record_order_written("EURUSD", "2026.09.17T17:00", rr=3.2)
    store.resolve_order_ack("EURUSD", "2026.09.17T17:00", "executed", 1)
    store.record_trade_close("EURUSD", "win", 3.2, "estimated_from_rr")
    store.record_dryrun_trade("GBPJPY", "2026.09.17T10:00", "2026.09.17T10:15", 1, "rebound",
                              190.0, 189.8, 190.6, 3.0, 0.0025, 0.5, 0.5)
    store.close_dryrun_trade("GBPJPY", "2026.09.17T10:00", "2026.09.17T11:00", 190.6, "take_profit", 3.0)
    store.record_trade_result("XAUUSD", "loss", trading_day="2026.09.17")
    store.record_config_version("2026-09-29_v1", "abc", note="test")
    store.close()

    logs = tmp_path / "logs"
    logs.mkdir()
    lg = PipelineLogger(logs, "2026-09-29_v1")
    day_bar = datetime.now().strftime("%Y.%m.%dT10:00")
    for mod, name in ((3, "pattern_classifier"), (4, "confirmation"), (10, "decision_engine")):
        lg.log(symbol="EURUSD", tf="M15", bar_time=day_bar, module=mod, module_name=name,
               checks=[Check("x", 1, ">0", True)], result="passed" if mod != 4 else "rejected",
               reason=None if mod != 4 else "no confirming impulse bar", next_module=None)


def test_all_pages_render_with_populated_artifacts(tmp_path, monkeypatch):
    _populate(tmp_path)
    at = _open(tmp_path, monkeypatch)
    for page in PAGES:
        _goto(at, page)
        _assert_clean(at, page)


def test_equity_frame_prefers_realized_r(tmp_path):
    import pandas as pd
    from dashboard.app import _equity_frame
    acks = pd.DataFrame([
        {"symbol": "EURUSD", "status": "executed", "order_written_at": "2026-09-17T10:00:00+00:00",
         "resolved_at": "2026-09-17T10:01:00+00:00", "pnl_r": 3.0, "closed_at": "2026-09-17T12:00:00+00:00"},
        {"symbol": "EURUSD", "status": "executed", "order_written_at": "2026-09-18T10:00:00+00:00",
         "resolved_at": "2026-09-18T10:01:00+00:00", "pnl_r": -1.0, "closed_at": "2026-09-18T12:00:00+00:00"},
    ])
    curve, label = _equity_frame(acks)
    assert "R" in label and list(curve["ВСЬОГО"]) == [3.0, 2.0]
    acks["pnl_r"] = None
    _, label2 = _equity_frame(acks)
    assert "кількість" in label2


def test_control_page_emergency_stop_writes_flag(tmp_path, monkeypatch):
    _populate(tmp_path)
    at = _open(tmp_path, monkeypatch)
    _goto(at, "Керування")
    stop_buttons = [b for b in at.button if "зупин" in (b.label or "").lower() and "зняти" not in (b.label or "").lower()]
    assert stop_buttons, [b.label for b in at.button]
    stop_buttons[0].click()
    at.run()
    _assert_clean(at, "Керування після стопу")
    from state.store import EMERGENCY_STOP_FLAG, StateStore
    s = StateStore(tmp_path / "state.db")
    assert s.get_runtime_flag(EMERGENCY_STOP_FLAG) == "1"
    s.close()
