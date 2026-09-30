import tempfile
from pathlib import Path

import pytest

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from decision.trade_manager import (
    check_daily_limit, daily_risk_pct, record_trade_opened, record_trade_result,
    risk_per_trade_pct, trading_day_from_bar_time,
)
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


def test_trading_day_from_bar_time():
    assert trading_day_from_bar_time("2026.09.17T17:00") == "2026.09.17"


def test_daily_risk_pct_is_midpoint(config):
    lo = config.get("money_management", "daily_risk_pct_min")
    hi = config.get("money_management", "daily_risk_pct_max")
    assert abs(daily_risk_pct(config) - (lo + hi) / 2.0) < 1e-12


def test_risk_per_trade_pct_divides_by_trades_per_day(config):
    n = config.get("money_management", "trades_per_day")
    assert abs(risk_per_trade_pct(config) - daily_risk_pct(config) / n) < 1e-12


def test_check_daily_limit_allows_fresh_day(config, store):
    result = check_daily_limit(store, "EURUSD", "2026.09.17T17:00", config)
    assert result.allowed is True
    assert result.reason == "ok"
    assert result.risk_pct_to_allocate > 0


def test_check_daily_limit_blocks_after_max_consecutive_losses(config, store):
    max_losses = config.get("money_management", "max_consecutive_losses")
    for _ in range(max_losses):
        store.record_trade_result("EURUSD", "loss")
    result = check_daily_limit(store, "EURUSD", "2026.09.17T17:00", config)
    assert result.allowed is False
    assert result.reason == "max_consecutive_losses_reached"


def test_check_daily_limit_blocks_after_trade_count_reached(config, store):
    max_trades = config.get("money_management", "trades_per_day")
    r_trade = risk_per_trade_pct(config)
    for _ in range(max_trades):
        record_trade_opened(store, "EURUSD", "2026.09.17T17:00", r_trade)
    result = check_daily_limit(store, "EURUSD", "2026.09.17T18:00", config)
    assert result.allowed is False
    assert result.reason == "daily_trade_count_reached"


def test_record_trade_opened_accumulates_daily_risk(config, store):
    record_trade_opened(store, "EURUSD", "2026.09.17T17:00", 0.005)
    record_trade_opened(store, "EURUSD", "2026.09.17T18:00", 0.005)
    used, count = store.get_daily_risk("EURUSD", "2026.09.17")
    assert count == 2
    assert abs(used - 0.010) < 1e-12


def test_record_trade_result_delegates_to_store(config, store):
    n = record_trade_result(store, "EURUSD", "loss")
    assert n == 1
    n2 = record_trade_result(store, "EURUSD", "win")
    assert n2 == 0


# --------------------------------------------------------------------
# Fix-крок 2: стоп після збитків діє ДО НАСТУПНОГО ДНЯ + ліміти в dry-run
# --------------------------------------------------------------------

def _lose(store, config, symbol, day, n):
    for _ in range(n):
        record_trade_result(store, symbol, "loss", trading_day=day, config=config)


def test_loss_streak_stop_applies_same_day_and_lifts_next_day(store, config):
    n = config.get("money_management", "max_consecutive_losses")
    _lose(store, config, "EURUSD", "2026.09.17", n)
    assert not check_daily_limit(store, "EURUSD", "2026.09.17T18:00", config).allowed
    assert check_daily_limit(store, "EURUSD", "2026.09.17T18:00", config).reason == "max_consecutive_losses_reached"
    nxt = check_daily_limit(store, "EURUSD", "2026.09.18T09:00", config)
    assert nxt.allowed                                            # раніше блокувалось назавжди


def test_new_loss_next_day_restarts_streak_from_one(store, config):
    n = config.get("money_management", "max_consecutive_losses")
    _lose(store, config, "EURUSD", "2026.09.17", n)
    assert record_trade_result(store, "EURUSD", "loss", trading_day="2026.09.18", config=config) == 1
    assert check_daily_limit(store, "EURUSD", "2026.09.18T12:00", config).allowed


def test_legacy_streak_without_day_stays_blocked(store, config):
    n = config.get("money_management", "max_consecutive_losses")
    for _ in range(n):
        store.record_trade_result("EURUSD", "loss")                # старий виклик без дня
    assert not check_daily_limit(store, "EURUSD", "2026.09.20T09:00", config).allowed


def test_win_clears_streak_day(store, config):
    _lose(store, config, "EURUSD", "2026.09.17", 2)
    record_trade_result(store, "EURUSD", "win", trading_day="2026.09.17", config=config)
    assert store.get_loss_streak("EURUSD") == (0, None)


def _dry_trade(store, symbol, bar_time, risk_pct, pnl_r=None, exit_bar_time=None):
    store.record_dryrun_trade(symbol, bar_time, bar_time, -1, "rebound", 1.1, 1.101, 1.097, 3.0, risk_pct, 0.5, 0.5)
    if pnl_r is not None:
        store.close_dryrun_trade(symbol, bar_time, exit_bar_time or bar_time, 1.1, "stop_loss", pnl_r)


def test_dryrun_daily_trade_count_limit_and_isolation_from_live_counters(store, config):
    n = config.get("money_management", "trades_per_day")
    r = risk_per_trade_pct(config)
    for i in range(n):
        _dry_trade(store, "EURUSD", f"2026.09.17T{9 + i:02d}:00", r)
    res = check_daily_limit(store, "EURUSD", "2026.09.17T20:00", config, dry_run=True)
    assert not res.allowed and res.reason == "daily_trade_count_reached"
    assert check_daily_limit(store, "EURUSD", "2026.09.17T20:00", config).allowed      # live-лічильники чисті
    assert check_daily_limit(store, "EURUSD", "2026.09.18T09:00", config, dry_run=True).allowed


def test_dryrun_loss_streak_blocks_then_lifts_next_day(store, config):
    n = config.get("money_management", "max_consecutive_losses")
    for i in range(n):
        _dry_trade(store, "EURUSD", f"2026.09.17T{9 + i:02d}:00", 0.0001, pnl_r=-1.0,
                   exit_bar_time=f"2026.09.17T{9 + i:02d}:30")
    blocked = check_daily_limit(store, "EURUSD", "2026.09.17T20:00", config, dry_run=True)
    assert blocked.reason in ("max_consecutive_losses_reached",)
    assert check_daily_limit(store, "EURUSD", "2026.09.18T09:00", config, dry_run=True).allowed


def test_dryrun_win_breaks_streak(store, config):
    _dry_trade(store, "EURUSD", "2026.09.17T09:00", 0.0001, pnl_r=-1.0, exit_bar_time="2026.09.17T09:30")
    _dry_trade(store, "EURUSD", "2026.09.17T10:00", 0.0001, pnl_r=3.0, exit_bar_time="2026.09.17T10:30")
    assert store.get_dryrun_loss_streak("EURUSD")[0] == 0


def test_old_db_gets_last_loss_day_column(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE consecutive_losses (symbol TEXT PRIMARY KEY, count INTEGER NOT NULL DEFAULT 0, "
              "last_trade_result TEXT, updated_at TEXT NOT NULL)")
    c.execute("INSERT INTO consecutive_losses VALUES ('EURUSD', 2, 'loss', 'x')")
    c.commit(); c.close()
    StateStore.reset_instance_for_tests()
    s = StateStore.instance(db)
    assert s.get_loss_streak("EURUSD") == (2, None)               # дані збережено, колонку додано
    StateStore.reset_instance_for_tests()
