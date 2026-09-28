from decision.entry_planner import plan_entry_and_take_profit
from signals.pattern_classifier import ActiveLevel
from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def test_plan_entry_picks_nearest_opposite_level_with_ok_rr():
    config = cfg()
    # long rebound від support 1.1500, delta_sl=0.0020 -> RR>=3 потребує TP на відстані >=0.0060
    levels = [
        ActiveLevel(id=1, price=1.1550, level_type="resistance", strength=2.0),   # RR=2.5 - замало
        ActiveLevel(id=2, price=1.1580, level_type="resistance", strength=2.0),   # RR=4.0 - ок
    ]
    plan = plan_entry_and_take_profit(
        level_price=1.1500, level_type="support", direction=1, active_levels=levels,
        delta_sl=0.0020, config=config, symbol="EURUSD",
    )
    assert plan.accepted is True
    assert plan.take_profit == 1.1580
    assert plan.levels_tried == 2
    assert plan.rr >= config.risk_param("EURUSD", "rr_min")


def test_plan_entry_rejects_when_no_level_satisfies_rr():
    config = cfg()
    levels = [ActiveLevel(id=1, price=1.1510, level_type="resistance", strength=1.0)]  # RR=0.5
    plan = plan_entry_and_take_profit(
        level_price=1.1500, level_type="support", direction=1, active_levels=levels,
        delta_sl=0.0020, config=config, symbol="EURUSD",
    )
    assert plan.accepted is False
    assert plan.reason == "no_level_satisfies_rr_min"
    assert plan.take_profit is None


def test_plan_entry_rejects_when_no_opposite_level_in_direction():
    config = cfg()
    levels = [ActiveLevel(id=1, price=1.1400, level_type="resistance", strength=1.0)]  # позаду напрямку
    plan = plan_entry_and_take_profit(
        level_price=1.1500, level_type="support", direction=1, active_levels=levels,
        delta_sl=0.0020, config=config, symbol="EURUSD",
    )
    assert plan.accepted is False
    assert plan.reason == "no_opposite_level_in_trade_direction"


def test_plan_entry_short_direction_mirrors_correctly():
    config = cfg()
    # short від resistance 1.1500, шукаємо support нижче
    levels = [
        ActiveLevel(id=1, price=1.1490, level_type="support", strength=1.0),   # замалий RR
        ActiveLevel(id=2, price=1.1400, level_type="support", strength=1.0),   # RR ok
    ]
    plan = plan_entry_and_take_profit(
        level_price=1.1500, level_type="resistance", direction=-1, active_levels=levels,
        delta_sl=0.0020, config=config, symbol="EURUSD",
    )
    assert plan.accepted is True
    assert plan.take_profit == 1.1400


def test_plan_entry_ignores_same_type_level_as_signal():
    config = cfg()
    # рівень ТОГО САМОГО типу, що й вхідний (support) -> не кандидат на TP
    levels = [ActiveLevel(id=2, price=1.1600, level_type="support", strength=1.0)]
    plan = plan_entry_and_take_profit(
        level_price=1.1500, level_type="support", direction=1, active_levels=levels,
        delta_sl=0.0020, config=config, symbol="EURUSD",
    )
    assert plan.accepted is False
    assert plan.reason == "no_opposite_level_in_trade_direction"
