from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from execution.decision_engine import Order, evaluate_signal


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def _base_kwargs(config, **overrides):
    kwargs = dict(
        symbol="EURUSD", bar_time="2026.09.17T17:15", direction=1,
        entry_price=1.1500, stop_loss=1.1480, take_profit=1.1600,
        rr=5.0, signal_type="rebound", ml_probability=0.7, tau=0.2,
        confirmed=True, gas_tank_ok=True, daily_limit_ok=True,
        portfolio_limit_ok=True, session_blocked=False, config=config,
    )
    kwargs.update(overrides)
    return kwargs


def test_evaluate_signal_accepts_when_all_pass():
    config = cfg()
    result = evaluate_signal(**_base_kwargs(config))
    assert result.accepted is True
    assert result.reason == "accepted"
    assert result.order is not None
    assert all(result.checks.values())


def test_evaluate_signal_rejects_low_rr():
    config = cfg()
    result = evaluate_signal(**_base_kwargs(config, rr=1.5))
    assert result.accepted is False
    assert result.reason == "rr_failed"
    assert result.order is None


def test_evaluate_signal_rejects_unconfirmed():
    config = cfg()
    result = evaluate_signal(**_base_kwargs(config, confirmed=False))
    assert result.accepted is False
    assert result.reason == "confirmed_failed"


def test_evaluate_signal_gas_tank_only_applies_to_breakout():
    config = cfg()
    # rebound з gas_tank_ok=False -> все одно приймається (gas tank не стосується rebound)
    result = evaluate_signal(**_base_kwargs(config, signal_type="rebound", gas_tank_ok=False))
    assert result.accepted is True

    # breakout з gas_tank_ok=False -> відхилено
    result2 = evaluate_signal(**_base_kwargs(config, signal_type="breakout", gas_tank_ok=False))
    assert result2.accepted is False
    assert result2.reason == "gas_tank_failed"


def test_evaluate_signal_rejects_daily_limit():
    config = cfg()
    result = evaluate_signal(**_base_kwargs(config, daily_limit_ok=False))
    assert result.accepted is False
    assert result.reason == "daily_limit_failed"


def test_evaluate_signal_rejects_portfolio_limit():
    config = cfg()
    result = evaluate_signal(**_base_kwargs(config, portfolio_limit_ok=False))
    assert result.accepted is False
    assert result.reason == "portfolio_limit_failed"


def test_evaluate_signal_rejects_session_blocked():
    config = cfg()
    result = evaluate_signal(**_base_kwargs(config, session_blocked=True))
    assert result.accepted is False
    assert result.reason == "session_failed"


def test_evaluate_signal_check_order_reports_first_failure():
    config = cfg()
    # і rr, і confirmed провалені одночасно -> reason має бути "rr_failed" (перша умова)
    result = evaluate_signal(**_base_kwargs(config, rr=0.5, confirmed=False))
    assert result.reason == "rr_failed"


def test_order_csv_row_matches_contract_format():
    order = Order(
        symbol="EURUSD", bar_time="2026.09.17T17:15", direction=1,
        entry_price=1.15, stop_loss=1.148, take_profit=1.16,
        ml_probability=0.7, tau=0.2, signal_type="rebound", rr=5.0,
    )
    assert Order.csv_header() == "symbol,bar_time,direction,entry_price,stop_loss,take_profit,ml_probability,tau,signal_type,rr"
    row = order.to_csv_row()
    assert row.split(",")[0] == "EURUSD"
    assert row.split(",")[1] == "2026.09.17T17:15"
    assert len(row.split(",")) == 10
