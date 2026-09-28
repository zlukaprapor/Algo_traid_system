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
