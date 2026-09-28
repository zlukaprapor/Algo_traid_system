from datetime import datetime, timedelta

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from decision.stop_engine import (
    check_atr_suitability, check_gas_tank, check_rr, compute_calc_stop, compute_gas_left,
    compute_stop, compute_technical_stop, is_new_local_extreme, select_final_stop,
)


def h1(dt, o, h, l, c) -> Bar:
    return Bar(symbol="EURUSD", timeframe="H1", bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def test_compute_calc_stop_uses_midpoint():
    config = cfg()
    entry = 1.1500
    delta = compute_calc_stop(entry, config, "EURUSD")
    k_mid = (config.risk_param("EURUSD", "sl_calc_pct_min") + config.risk_param("EURUSD", "sl_calc_pct_max")) / 2
    assert abs(delta - k_mid * entry) < 1e-12


def test_technical_stop_long_below_level():
    config = cfg()
    sl_tech, delta_tech = compute_technical_stop(entry_price=1.1500, level_price=1.1500, direction=1,
                                                  config=config, symbol="EURUSD")
    buffer_points = config.risk_param("EURUSD", "sl_tech_offset_points")
    expected_buffer = config.symbol("EURUSD").price_delta(buffer_points)
    assert sl_tech == 1.1500 - expected_buffer
    assert abs(delta_tech - expected_buffer) < 1e-12


def test_technical_stop_short_above_level():
    config = cfg()
    sl_tech, delta_tech = compute_technical_stop(entry_price=1.1500, level_price=1.1500, direction=-1,
                                                  config=config, symbol="EURUSD")
    buffer_points = config.risk_param("EURUSD", "sl_tech_offset_points")
    expected_buffer = config.symbol("EURUSD").price_delta(buffer_points)
    assert sl_tech == 1.1500 + expected_buffer
    assert abs(delta_tech - expected_buffer) < 1e-12


def test_select_final_stop_prefers_technical_when_within_ratio():
    config = cfg()
    result = select_final_stop(entry_price=1.1500, direction=1, delta_tech=0.00002, delta_calc=0.0015,
                                config=config, symbol="EURUSD")
    assert result.source == "technical"
    assert result.delta_sl == 0.00002
    assert result.sl == 1.1500 - 0.00002


def test_select_final_stop_falls_back_to_calculated_when_tech_too_wide():
    config = cfg()
    # δ_tech > 1.2 * δ_calc -> має впасти на calculated
    result = select_final_stop(entry_price=1.1500, direction=1, delta_tech=0.01, delta_calc=0.001,
                                config=config, symbol="EURUSD")
    assert result.source == "calculated"
    assert result.delta_sl == 0.001


def test_compute_stop_end_to_end():
    config = cfg()
    result = compute_stop(entry_price=1.1500, level_price=1.1500, direction=1, config=config, symbol="EURUSD")
    assert result.delta_sl > 0
    assert result.sl < 1.1500  # long -> стоп нижче входу


def test_check_rr_accept_and_reject():
    config = cfg()
    rr_ok, ok = check_rr(entry_price=1.1500, take_profit=1.1600, delta_sl=0.0030, config=config, symbol="EURUSD")
    assert ok is True
    assert abs(rr_ok - (0.0100 / 0.0030)) < 1e-9

    rr_bad, not_ok = check_rr(entry_price=1.1500, take_profit=1.1520, delta_sl=0.0030, config=config, symbol="EURUSD")
    assert not_ok is False


def test_check_rr_zero_delta_sl_rejected():
    config = cfg()
    rr, ok = check_rr(1.15, 1.16, 0.0, config, "EURUSD")
    assert ok is False
    assert rr == 0.0


def test_check_atr_suitability():
    config = cfg()
    ratio = config.risk_param("EURUSD", "atr_to_stop_min_ratio")
    delta_sl = 0.0010
    assert check_atr_suitability(atr_daily=ratio * delta_sl, delta_sl=delta_sl, config=config, symbol="EURUSD")
    assert not check_atr_suitability(atr_daily=ratio * delta_sl * 0.5, delta_sl=delta_sl, config=config, symbol="EURUSD")


def test_compute_gas_left():
    assert abs(compute_gas_left(close_price=1.1050, open_of_day=1.1000, atr_daily=0.0100) - 0.5) < 1e-9
    assert compute_gas_left(close_price=1.1000, open_of_day=1.1000, atr_daily=0.0) == 0.0


def test_check_gas_tank_blocks_when_low_and_not_extreme():
    config = cfg()
    gas_left, ok = check_gas_tank(close_price=1.1095, open_of_day=1.1000, atr_daily=0.0100,
                                   is_new_local_extreme=False, config=config, symbol="EURUSD")
    assert gas_left < config.risk_param("EURUSD", "gas_tank_threshold")
    assert ok is False


def test_check_gas_tank_allows_when_new_extreme_despite_low_gas():
    config = cfg()
    gas_left, ok = check_gas_tank(close_price=1.1095, open_of_day=1.1000, atr_daily=0.0100,
                                   is_new_local_extreme=True, config=config, symbol="EURUSD")
    assert ok is True


def test_is_new_local_extreme_long():
    config = cfg()
    base = datetime(2026, 1, 1)
    closes = [1.10, 1.105, 1.102, 1.108, 1.1200]  # останній — новий максимум
    bars = [h1(base + timedelta(hours=k), c, c + 0.001, c - 0.001, c) for k, c in enumerate(closes)]
    assert is_new_local_extreme(bars, i=4, direction=1, config=config, symbol="EURUSD") is True
    assert is_new_local_extreme(bars, i=2, direction=1, config=config, symbol="EURUSD") is False


def test_is_new_local_extreme_short():
    config = cfg()
    base = datetime(2026, 1, 1)
    closes = [1.10, 1.095, 1.098, 1.090, 1.0800]  # останній — новий мінімум
    bars = [h1(base + timedelta(hours=k), c, c + 0.001, c - 0.001, c) for k, c in enumerate(closes)]
    assert is_new_local_extreme(bars, i=4, direction=-1, config=config, symbol="EURUSD") is True
