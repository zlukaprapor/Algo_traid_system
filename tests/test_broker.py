import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from execution.broker import (
    is_ack_timed_out, read_status_json, reconcile_pending_acks, submit_order, write_order_csv,
)
from execution.decision_engine import Order
from state.store import StateStore


@pytest.fixture()
def config():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


@pytest.fixture()
def store():
    StateStore.reset_instance_for_tests()
    with tempfile.TemporaryDirectory() as tmp:
        s = StateStore.instance(Path(tmp) / "state.db")
        yield s
        StateStore.reset_instance_for_tests()


def sample_order(bar_time="2026.09.17T17:15") -> Order:
    return Order(
        symbol="EURUSD", bar_time=bar_time, direction=1,
        entry_price=1.15, stop_loss=1.148, take_profit=1.16,
        ml_probability=0.7, tau=0.2, signal_type="rebound", rr=5.0,
    )


def test_write_order_csv_atomic_and_correct_content(tmp_path):
    order = sample_order()
    path = write_order_csv(order, tmp_path)
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == Order.csv_header()
    assert lines[1] == order.to_csv_row()


def test_submit_order_records_pending_ack(tmp_path, store):
    order = sample_order()
    submit_order(order, tmp_path, store)
    pending = store.get_pending_order_acks("EURUSD")
    assert len(pending) == 1
    assert pending[0]["bar_time"] == order.bar_time


def test_read_status_json_missing_file_returns_none(tmp_path):
    assert read_status_json(tmp_path, "EURUSD") is None


def test_read_status_json_corrupted_returns_none(tmp_path):
    (tmp_path / "EURUSD_status.json").write_text("{not valid json", encoding="utf-8")
    assert read_status_json(tmp_path, "EURUSD") is None


def test_read_status_json_valid(tmp_path):
    payload = {"symbol": "EURUSD", "position_open": True, "ticket": 123456,
               "opened_at": "2026.09.17 17:15:03", "updated_at": "2026.09.17 17:20:03"}
    (tmp_path / "EURUSD_status.json").write_text(json.dumps(payload), encoding="utf-8")
    result = read_status_json(tmp_path, "EURUSD")
    assert result == payload


def test_is_ack_timed_out():
    written = datetime(2026, 9, 17, 17, 0, tzinfo=timezone.utc).isoformat(timespec="seconds")
    now_before = datetime(2026, 9, 17, 17, 4, tzinfo=timezone.utc)
    now_after = datetime(2026, 9, 17, 17, 6, tzinfo=timezone.utc)
    assert is_ack_timed_out(written, timeout_min=5, now=now_before) is False
    assert is_ack_timed_out(written, timeout_min=5, now=now_after) is True


def test_reconcile_marks_executed_when_status_shows_position_open(tmp_path, config, store):
    order = sample_order()
    submit_order(order, tmp_path, store)
    (tmp_path / "EURUSD_status.json").write_text(json.dumps({
        "symbol": "EURUSD", "position_open": True, "ticket": 987654,
        "opened_at": "x", "updated_at": "y",
    }), encoding="utf-8")

    events = reconcile_pending_acks(store, config, tmp_path, now=datetime.now(timezone.utc))
    assert len(events) == 1
    assert events[0]["status"] == "executed"
    assert events[0]["ticket"] == 987654
    assert store.get_pending_order_acks("EURUSD") == []


def test_reconcile_marks_presumed_rejected_after_timeout(tmp_path, config, store):
    order = sample_order()
    submit_order(order, tmp_path, store)
    timeout_min = config.get("execution", "order_ack_timeout_min")
    future = datetime.now(timezone.utc) + timedelta(minutes=timeout_min + 1)

    events = reconcile_pending_acks(store, config, tmp_path, now=future)
    assert len(events) == 1
    assert events[0]["status"] == "presumed_rejected_by_ea"
    assert store.get_pending_order_acks("EURUSD") == []


def test_reconcile_leaves_pending_when_not_yet_timed_out(tmp_path, config, store):
    order = sample_order()
    submit_order(order, tmp_path, store)
    events = reconcile_pending_acks(store, config, tmp_path, now=datetime.now(timezone.utc))
    assert events == []
    assert len(store.get_pending_order_acks("EURUSD")) == 1
