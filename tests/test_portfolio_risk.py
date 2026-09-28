from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from decision.portfolio_risk import (
    OpenPosition, check_portfolio_limit, compute_group_risk, find_correlation_group,
)


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def test_find_correlation_group_eurusd_xauusd():
    config = cfg()
    found = find_correlation_group("EURUSD", config)
    assert found is not None
    name, symbols = found
    assert name == "usd_group"
    assert "XAUUSD" in symbols


def test_find_correlation_group_none_for_unlisted_symbol():
    config = cfg()
    assert find_correlation_group("USDCAD", config) is None


def test_compute_group_risk_signed_sum_same_direction():
    positions = [OpenPosition("EURUSD", 1, 0.01), OpenPosition("XAUUSD", 1, 0.01)]
    risk = compute_group_risk(positions, {"EURUSD", "XAUUSD"}, "EURUSD", 1, 0.01)
    assert abs(risk - 0.03) < 1e-12


def test_compute_group_risk_opposite_directions_partially_hedge():
    positions = [OpenPosition("EURUSD", 1, 0.02)]
    risk = compute_group_risk(positions, {"EURUSD", "XAUUSD"}, "XAUUSD", -1, 0.015)
    assert abs(risk - 0.005) < 1e-12


def test_check_portfolio_limit_allows_when_not_in_group():
    config = cfg()
    result = check_portfolio_limit([], "USDCAD", 1, 0.02, config)
    assert result.allowed is True
    assert result.reason == "not_in_correlation_group"


def test_check_portfolio_limit_blocks_when_over_max_group_risk():
    config = cfg()
    max_group = config.get("portfolio_risk", "max_group_risk_pct")
    positions = [OpenPosition("EURUSD", 1, max_group)]
    result = check_portfolio_limit(positions, "XAUUSD", 1, 0.01, config)
    assert result.allowed is False
    assert result.reason == "portfolio_group_risk_exceeded"
    assert result.group_name == "usd_group"


def test_check_portfolio_limit_allows_at_exact_limit():
    config = cfg()
    max_group = config.get("portfolio_risk", "max_group_risk_pct")
    result = check_portfolio_limit([], "GBPJPY", 1, max_group, config)
    assert result.allowed is True
    assert result.group_name == "jpy_group"
