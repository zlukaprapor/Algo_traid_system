import tempfile
from pathlib import Path

import pytest

from state.store import StateStore


@pytest.fixture()
def store():
    StateStore.reset_instance_for_tests()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test_state.db"
        s = StateStore.instance(db_path)
        yield s
        StateStore.reset_instance_for_tests()


def test_schema_created(store):
    tables = {r["name"] for r in store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    expected = {
        "daily_risk_counters", "consecutive_losses", "active_levels",
        "rebound_progress", "order_acks", "config_versions",
    }
    assert expected.issubset(tables)


def test_daily_risk_accumulates(store):
    store.add_daily_risk("EURUSD", "2026-09-20", 0.01)
    store.add_daily_risk("EURUSD", "2026-09-20", 0.015)
    used, count = store.get_daily_risk("EURUSD", "2026-09-20")
    assert abs(used - 0.025) < 1e-9
    assert count == 2


def test_consecutive_losses_reset_on_win(store):
    store.record_trade_result("EURUSD", "loss")
    store.record_trade_result("EURUSD", "loss")
    assert store.get_consecutive_losses("EURUSD") == 2
    store.record_trade_result("EURUSD", "win")
    assert store.get_consecutive_losses("EURUSD") == 0


def test_active_levels_lifecycle(store):
    level_id = store.insert_level(
        "EURUSD", price=1.1500, level_type="resistance", strength=2.5,
        touches=3, false_breakouts=1, is_paranormal=False,
        first_touch_time="2026.09.01T00:00", last_touch_time="2026.09.10T00:00",
    )
    levels = store.get_active_levels("EURUSD")
    assert len(levels) == 1
    assert levels[0]["id"] == level_id

    store.update_level_touch(level_id, touches_delta=1, false_breakouts_delta=0,
                              strength=3.0, last_touch_time="2026.09.15T00:00")
    levels = store.get_active_levels("EURUSD")
    assert levels[0]["touches"] == 4
    assert levels[0]["strength"] == 3.0

    archived = store.archive_stale_levels("EURUSD", cutoff_iso="2026.09.20T00:00")
    assert archived == 1
    assert store.get_active_levels("EURUSD") == []


def test_order_ack_flow(store):
    store.record_order_written("EURUSD", "2026.09.17T17:00")
    pending = store.get_pending_order_acks("EURUSD")
    assert len(pending) == 1
    assert pending[0]["status"] == "pending"

    store.resolve_order_ack("EURUSD", "2026.09.17T17:00", "executed", ticket=123456)
    pending = store.get_pending_order_acks("EURUSD")
    assert pending == []


def test_rebound_progress(store):
    level_id = store.insert_level(
        "GBPJPY", price=195.500, level_type="support", strength=1.0,
        touches=3, false_breakouts=0, is_paranormal=False,
        first_touch_time="2026.09.01T00:00", last_touch_time="2026.09.01T00:00",
    )
    store.set_rebound_stage("GBPJPY", level_id, "BSU", "2026.09.17T15:00")
    assert store.get_rebound_stage("GBPJPY", level_id) == "BSU"
    store.set_rebound_stage("GBPJPY", level_id, "BPU1", "2026.09.17T15:15")
    assert store.get_rebound_stage("GBPJPY", level_id) == "BPU1"


# --------------------------------------------------------------------
# Fix-крок 3: реалізований PnL в order_acks
# --------------------------------------------------------------------

def _mk_store(tmp_path):
    from state.store import StateStore
    StateStore.reset_instance_for_tests()
    return StateStore.instance(tmp_path / "s.db")


def test_trade_close_writes_result_into_latest_executed_ack(tmp_path):
    s = _mk_store(tmp_path)
    s.record_order_written("EURUSD", "2026.09.17T10:00", rr=3.2)
    s.resolve_order_ack("EURUSD", "2026.09.17T10:00", "executed", 111)
    assert s.record_trade_close("EURUSD", "win", 3.2, "estimated_from_rr") == "2026.09.17T10:00"
    row = s.get_order_ack("EURUSD", "2026.09.17T10:00")
    assert (row["result"], row["pnl_r"], row["pnl_source"], row["rr"]) == ("win", 3.2, "estimated_from_rr", 3.2)
    assert s.record_trade_close("EURUSD", "loss", -1.0, "estimated_from_rr") is None      # ack вже закритий
    assert s.list_realized_r("EURUSD") == [3.2]
    s.close()


def test_trade_close_ignores_pending_and_rejected(tmp_path):
    s = _mk_store(tmp_path)
    s.record_order_written("EURUSD", "2026.09.17T10:00", rr=3.0)                            # pending
    assert s.record_trade_close("EURUSD", "loss", -1.0, "estimated_from_rr") is None
    s.close()


def test_old_order_acks_table_is_migrated(tmp_path):
    import sqlite3
    from state.store import StateStore
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE order_acks (symbol TEXT NOT NULL, bar_time TEXT NOT NULL, order_written_at TEXT NOT NULL, "
              "status TEXT NOT NULL DEFAULT 'pending', ticket INTEGER, resolved_at TEXT, PRIMARY KEY (symbol, bar_time))")
    c.execute("INSERT INTO order_acks VALUES ('EURUSD','2026.09.01T10:00','x','executed',1,'y')")
    c.commit(); c.close()
    StateStore.reset_instance_for_tests()
    s = StateStore.instance(db)
    assert s.get_order_ack("EURUSD", "2026.09.01T10:00")["pnl_r"] is None
    assert s.record_trade_close("EURUSD", "loss", -1.0, "estimated_from_rr") == "2026.09.01T10:00"
    s.close()
