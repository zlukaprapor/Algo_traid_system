import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from backtest.engine import BacktestResult, ClosedTrade, _day_open, _simulate_trade_outcome, _warmup_index, run_backtest
from state.store import StateStore


def h1(dt, o, h, l, c) -> Bar:
    return Bar(symbol="EURUSD", timeframe="H1", bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def m15(dt, o, h, l, c) -> Bar:
    return Bar(symbol="EURUSD", timeframe="M15", bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


# --------------------------------------------------------------------
# _day_open
# --------------------------------------------------------------------

def test_day_open_returns_first_bar_open_of_current_day():
    base = datetime(2026, 3, 1, 0, 0)
    bars = [
        h1(base, 1.1000, 1.1010, 1.0990, 1.1005),
        h1(base + timedelta(hours=1), 1.1005, 1.1020, 1.1000, 1.1015),
        h1(base + timedelta(hours=2), 1.1015, 1.1030, 1.1010, 1.1025),
    ]
    assert _day_open(bars) == 1.1000


def test_day_open_ignores_previous_day_bars():
    day1 = datetime(2026, 3, 1, 22, 0)
    day2 = datetime(2026, 3, 2, 1, 0)
    bars = [
        h1(day1, 1.2000, 1.2010, 1.1990, 1.2005),   # день 1 — має бути проігнорований
        h1(day2, 1.1000, 1.1010, 1.0990, 1.1005),   # день 2, відкриває день
        h1(day2 + timedelta(hours=1), 1.1005, 1.1020, 1.1000, 1.1015),
    ]
    assert _day_open(bars) == 1.1000


def test_day_open_empty_history_returns_zero():
    assert _day_open([]) == 0.0


# --------------------------------------------------------------------
# _warmup_index
# --------------------------------------------------------------------

def test_warmup_index_counts_fully_closed_h1_bars():
    base = datetime(2026, 3, 1, 0, 0)
    h1_bars = [h1(base + timedelta(hours=k), 1.10, 1.101, 1.099, 1.10) for k in range(5)]
    # перший M15-бар о 03:00 -> H1-бари 0,1,2 закриті (bar+1год <= 03:00), бар3(03:00-04:00) ще ні
    first_m15_dt = datetime(2026, 3, 1, 3, 0)
    assert _warmup_index(h1_bars, first_m15_dt) == 3


def test_warmup_index_zero_when_no_history_before_m15():
    h1_bars = [h1(datetime(2026, 3, 1, 5, 0), 1.10, 1.101, 1.099, 1.10)]
    first_m15_dt = datetime(2026, 3, 1, 0, 0)
    assert _warmup_index(h1_bars, first_m15_dt) == 0


def test_warmup_index_all_bars_when_m15_far_in_future():
    base = datetime(2026, 3, 1, 0, 0)
    h1_bars = [h1(base + timedelta(hours=k), 1.10, 1.101, 1.099, 1.10) for k in range(5)]
    first_m15_dt = datetime(2026, 3, 5, 0, 0)
    assert _warmup_index(h1_bars, first_m15_dt) == 5


# --------------------------------------------------------------------
# _simulate_trade_outcome
# --------------------------------------------------------------------

def _m15_series(base, closes_highs_lows):
    return [m15(base + timedelta(minutes=15 * k), c, h, l, c) for k, (c, h, l) in enumerate(closes_highs_lows)]


def test_simulate_trade_outcome_take_profit_long():
    config = cfg()
    base = datetime(2026, 3, 1, 12, 0)
    bars = _m15_series(base, [
        (1.1010, 1.1015, 1.1005),
        (1.1050, 1.1060, 1.1040),   # TP=1.1050 зачеплено
    ])
    trade, last_idx = _simulate_trade_outcome(
        symbol="EURUSD", direction=1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1050, delta_sl=0.0050, rr_planned=1.0,
        ml_probability=0.6, tau=0.3, m15_bars=bars, start_index=0, config=config,
    )
    assert trade is not None
    assert trade.exit_reason == "take_profit"
    assert trade.pnl_r == 1.0
    assert trade.exit_price == 1.1050


def test_simulate_trade_outcome_stop_loss_long():
    config = cfg()
    base = datetime(2026, 3, 1, 12, 0)
    bars = _m15_series(base, [
        (1.0970, 1.0980, 1.0940),   # SL=1.0950 зачеплено (low<=SL)
    ])
    trade, last_idx = _simulate_trade_outcome(
        symbol="EURUSD", direction=1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1050, delta_sl=0.0050, rr_planned=1.0,
        ml_probability=0.6, tau=0.3, m15_bars=bars, start_index=0, config=config,
    )
    assert trade is not None
    assert trade.exit_reason == "stop_loss"
    assert trade.pnl_r == -1.0
    assert trade.exit_price == 1.0950


def test_simulate_trade_outcome_short_direction_mirrors():
    config = cfg()
    base = datetime(2026, 3, 1, 12, 0)
    bars = _m15_series(base, [
        (1.0950, 1.0960, 1.0940),   # short: TP=1.0950 зачеплено (low<=TP)
    ])
    trade, _ = _simulate_trade_outcome(
        symbol="EURUSD", direction=-1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.1000,
        stop_loss=1.1050, take_profit=1.0950, delta_sl=0.0050, rr_planned=1.0,
        ml_probability=0.6, tau=0.3, m15_bars=bars, start_index=0, config=config,
    )
    assert trade.exit_reason == "take_profit"
    assert trade.exit_price == 1.0950


def test_simulate_trade_outcome_same_bar_sl_and_tp_prefers_sl():
    config = cfg()
    base = datetime(2026, 3, 1, 12, 0)
    # один бар зачіпає і SL(1.0950, low<=SL), і TP(1.1050, high>=TP)
    bars = _m15_series(base, [(1.1000, 1.1060, 1.0940)])
    trade, _ = _simulate_trade_outcome(
        symbol="EURUSD", direction=1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1050, delta_sl=0.0050, rr_planned=1.0,
        ml_probability=0.6, tau=0.3, m15_bars=bars, start_index=0, config=config,
    )
    assert trade.exit_reason == "stop_loss"   # песимістичне припущення


def test_simulate_trade_outcome_time_stop_when_deadline_reached():
    config = cfg()
    max_bars = config.get("trade_lifecycle", "max_bars_open")
    base = datetime(2026, 3, 1, 12, 0)
    # жоден бар не зачіпає SL/TP; барів рівно на дедлайн + запас
    bars = _m15_series(base, [(1.1005, 1.1010, 1.1000) for _ in range(max_bars + 2)])
    trade, _ = _simulate_trade_outcome(
        symbol="EURUSD", direction=1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1500, delta_sl=0.0050, rr_planned=10.0,
        ml_probability=0.6, tau=0.3, m15_bars=bars, start_index=0, config=config,
    )
    assert trade is not None
    assert trade.exit_reason == "time_stop"
    # pnl_r = direction*(close-entry)/delta_sl = 1*(1.1005-1.1000)/0.0050 = 0.1
    assert abs(trade.pnl_r - 0.1) < 1e-9


def test_simulate_trade_outcome_none_when_data_runs_out():
    config = cfg()
    base = datetime(2026, 3, 1, 12, 0)
    bars = _m15_series(base, [(1.1005, 1.1010, 1.1000)])   # 1 бар, далеко від SL/TP/дедлайну
    trade, last_idx = _simulate_trade_outcome(
        symbol="EURUSD", direction=1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.1000,
        stop_loss=1.0500, take_profit=1.1500, delta_sl=0.0500, rr_planned=1.0,
        ml_probability=0.6, tau=0.3, m15_bars=bars, start_index=0, config=config,
    )
    assert trade is None
    assert last_idx == len(bars) - 1


# --------------------------------------------------------------------
# BacktestResult властивості
# --------------------------------------------------------------------

def _trade(pnl_r, exit_reason="take_profit") -> ClosedTrade:
    return ClosedTrade(
        symbol="EURUSD", direction=1, signal_type="rebound",
        entry_bar_time="2026.03.01T12:00", entry_price=1.10, stop_loss=1.095, take_profit=1.11,
        exit_bar_time="2026.03.01T13:00", exit_price=1.11, exit_reason=exit_reason,
        rr_planned=2.0, pnl_r=pnl_r, ml_probability=0.6, tau=0.3,
    )


def test_backtest_result_win_rate_and_total_r():
    result = BacktestResult(trades=[_trade(2.0), _trade(-1.0), _trade(3.0)], rejected_counts={}, open_at_end=0)
    assert abs(result.win_rate - 2 / 3) < 1e-9
    assert abs(result.total_r - 4.0) < 1e-9


def test_backtest_result_exit_reason_counts():
    result = BacktestResult(
        trades=[_trade(1.0, "take_profit"), _trade(-1.0, "stop_loss"), _trade(0.2, "time_stop")],
        rejected_counts={}, open_at_end=0,
    )
    assert result.exit_reason_counts == {"take_profit": 1, "stop_loss": 1, "time_stop": 1}


def test_backtest_result_empty_win_rate_is_zero():
    result = BacktestResult(trades=[], rejected_counts={}, open_at_end=0)
    assert result.win_rate == 0.0
    assert result.total_r == 0.0


# --------------------------------------------------------------------
# run_backtest — наскрізна інтеграція (Модулі 2-10 через один прогін)
# --------------------------------------------------------------------

def _background_h1_history(days: int = 20):
    """Фонова H1-історія без кластеризації у власні рівні (ціна щодня
    зсувається на 0.0003 — набагато більше за ε=0.000015, тому жодні
    3+ дотики не потраплять у той самий кластер level_engine). Слугує
    лише для ADR (денний діапазон ≈0.0020) і warmup/gas-tank — рівні
    для самого тесту вставляються напряму в store, щоб сигнал у
    тестовому сценарії був єдиним активним кандидатом, а не змагався
    з випадково народженими фоновими рівнями."""
    start = datetime(2026, 1, 1, 0, 0)
    bars = []
    for d in range(days):
        dt = start + timedelta(days=d)
        o = 1.1500 + d * 0.0003
        bars.append(h1(dt, o, o + 0.0010, o - 0.0010, o + 0.0002))
    return bars


def _insert_level(store, price, level_type, strength=5.0):
    return store.insert_level(
        "EURUSD", price=price, level_type=level_type, strength=strength,
        touches=4, false_breakouts=0, is_paranormal=False,
        first_touch_time="2026.01.01T00:00", last_touch_time="2026.01.05T00:00",
    )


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


def test_run_backtest_end_to_end_take_profit(config, store):
    """Повний ланцюжок: дотик support(1.10000) -> rebound (11.3.2) ->
    підтвердження імпульсом (11.4) -> entry=L, TP=найближчий resistance
    (11.5) -> технічний SL (11.7) -> RR-фільтр -> AND-гейт (11.11) ->
    ClosedTrade із виходом по TP."""
    h1_bars = _background_h1_history()
    _insert_level(store, 1.10000, "support")
    _insert_level(store, 1.10500, "resistance")

    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [
        m15(m15_day, 1.10005, 1.10015, 1.10000, 1.10010),                       # дотик рівня
        m15(m15_day + timedelta(minutes=15), 1.10010, 1.10210, 1.10005, 1.10200),  # розворот -> rebound
        m15(m15_day + timedelta(minutes=30), 1.10200, 1.10300, 1.10190, 1.10290),  # імпульс, TP ще не зачеплено
        m15(m15_day + timedelta(minutes=45), 1.10290, 1.10300, 1.10250, 1.10270),  # кінець вікна підтвердження
        m15(m15_day + timedelta(minutes=60), 1.10270, 1.10280, 1.10240, 1.10250),
        # Етап 6: ліміт-вхід на L виконується лише коли ціна повертається до рівня (після вікна підтвердження)
        m15(m15_day + timedelta(minutes=75), 1.10250, 1.10260, 1.10000, 1.10040),  # торкається L -> заповнення
        m15(m15_day + timedelta(minutes=90), 1.10040, 1.10660, 1.10030, 1.10650),  # TP зачеплено
    ]

    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.direction == 1
    assert trade.signal_type == "rebound"
    assert trade.entry_price == 1.10000
    assert trade.exit_reason == "take_profit"
    assert trade.take_profit == 1.10500
    assert trade.pnl_r > 0
    assert result.win_rate == 1.0


def test_run_backtest_end_to_end_stop_loss(config, store):
    """Той самий сигнал, але після підтвердження ціна різко йде проти
    угоди й зачіплює (тісний, 1.5-пунктовий) технічний стоп."""
    h1_bars = _background_h1_history()
    _insert_level(store, 1.10000, "support")
    _insert_level(store, 1.20000, "resistance")   # далеко -> не заважає SL-сценарію

    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [
        m15(m15_day, 1.10005, 1.10015, 1.10000, 1.10010),
        m15(m15_day + timedelta(minutes=15), 1.10010, 1.10210, 1.10005, 1.10200),
        m15(m15_day + timedelta(minutes=30), 1.10200, 1.10300, 1.10190, 1.10290),  # підтверджує, SL/TP не зачіплено
        m15(m15_day + timedelta(minutes=45), 1.10290, 1.10300, 1.10250, 1.10270),
        m15(m15_day + timedelta(minutes=60), 1.10270, 1.10280, 1.10240, 1.10250),
        m15(m15_day + timedelta(minutes=75), 1.10250, 1.10260, 1.09990, 1.10000),  # заповнення на L і пробиття SL
    ]

    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_reason == "stop_loss"
    assert trade.pnl_r == -1.0
    assert trade.stop_loss == pytest.approx(1.099985, abs=1e-9)
    # Етап 6: день збитку фіксується, інакше стоп 11.8 після 3 збитків ніколи б не знімався
    count, last_loss_day = store.get_loss_streak("EURUSD")
    assert count == 1 and last_loss_day == trade.exit_bar_time[:10]


def test_run_backtest_rejects_when_no_opposite_level_for_tp(config, store):
    """Той самий rebound-сигнал, але без жодного resistance-рівня для TP
    -> entry_planner відхиляє (11.5), угода не відкривається."""
    h1_bars = _background_h1_history()
    _insert_level(store, 1.10000, "support")   # лише support, TP взяти нема звідки

    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [
        m15(m15_day, 1.10005, 1.10015, 1.10000, 1.10010),
        m15(m15_day + timedelta(minutes=15), 1.10010, 1.10210, 1.10005, 1.10200),
        m15(m15_day + timedelta(minutes=30), 1.10200, 1.10660, 1.10190, 1.10650),
    ]

    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store)

    assert result.trades == []
    assert result.rejected_counts.get("entry_planner_no_opposite_level_in_trade_direction") == 1


def test_run_backtest_no_active_levels_produces_no_trades(config, store):
    h1_bars = _background_h1_history()
    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [m15(m15_day + timedelta(minutes=15 * k), 1.1050, 1.1055, 1.1045, 1.1050) for k in range(5)]

    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store)

    assert result.trades == []
    assert result.rejected_counts == {}


def test_run_backtest_empty_m15_returns_empty_result(config, store):
    h1_bars = _background_h1_history()
    result = run_backtest("EURUSD", h1_bars, [], config, store)
    assert result.trades == []
    assert result.open_at_end == 0


# ---- find_limit_fill_index (Етап 6: усунення lookahead — вхід не раніше, ніж після вікна підтвердження) ----

def _fill_bars(specs, start=datetime(2026, 1, 6, 0, 0)):
    return [
        Bar(symbol="EURUSD", timeframe="M15", bar_time_raw=(start + timedelta(minutes=15 * k)).strftime("%Y.%m.%dT%H:%M"),
            bar_time_dt=start + timedelta(minutes=15 * k), open=o, high=h, low=l, close=c,
            tick_volume=1, spread=1, real_volume=0)
        for k, (o, h, l, c) in enumerate(specs)
    ]


def test_limit_fill_long_waits_for_price_to_reach_entry():
    from backtest.engine import find_limit_fill_index
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    bars = _fill_bars([(1.1520, 1.1530, 1.1515, 1.1525), (1.1525, 1.1528, 1.1510, 1.1512), (1.1512, 1.1514, 1.1498, 1.1500)])
    idx, status = find_limit_fill_index(+1, 1.1500, 1.1560, "2026.01.06T00:00", bars, 0, config)
    assert (idx, status) == (2, "filled")      # на барах 0..1 ціна ще вище L


def test_limit_fill_cancelled_when_tp_reached_before_entry():
    from backtest.engine import find_limit_fill_index
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    bars = _fill_bars([(1.1520, 1.1530, 1.1515, 1.1525), (1.1525, 1.1565, 1.1520, 1.1560)])
    idx, status = find_limit_fill_index(+1, 1.1500, 1.1560, "2026.01.06T00:00", bars, 0, config)
    assert idx is None and status == "tp_before_fill"


def test_limit_fill_short_mirrors():
    from backtest.engine import find_limit_fill_index
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    bars = _fill_bars([(1.1480, 1.1490, 1.1470, 1.1475), (1.1475, 1.1502, 1.1474, 1.1498)])
    idx, status = find_limit_fill_index(-1, 1.1500, 1.1440, "2026.01.06T00:00", bars, 0, config)
    assert (idx, status) == (1, "filled")


def test_limit_fill_expires_without_touch():
    from backtest.engine import find_limit_fill_index
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    n = config.get("trade_lifecycle", "max_bars_open") + 5
    bars = _fill_bars([(1.1520, 1.1525, 1.1515, 1.1520)] * n)
    idx, status = find_limit_fill_index(+1, 1.1500, 1.1560, "2026.01.06T00:00", bars, 0, config)
    assert idx is None and status == "expired_before_fill"


def test_run_backtest_order_cancelled_when_price_runs_to_tp_without_returning_to_entry(config, store):
    """Регресія lookahead (Етап 6): rebound підтвердився, але ціна не повернулась до L і одразу пішла
    до TP — ліміт-наказ на L не виконується, угоди немає (раніше рахувався умовний виграш)."""
    h1_bars = _background_h1_history()
    _insert_level(store, 1.10000, "support")
    _insert_level(store, 1.10500, "resistance")
    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [
        m15(m15_day, 1.10005, 1.10015, 1.10000, 1.10010),
        m15(m15_day + timedelta(minutes=15), 1.10010, 1.10210, 1.10005, 1.10200),
        m15(m15_day + timedelta(minutes=30), 1.10200, 1.10300, 1.10190, 1.10290),
        m15(m15_day + timedelta(minutes=45), 1.10290, 1.10300, 1.10250, 1.10270),
        m15(m15_day + timedelta(minutes=60), 1.10270, 1.10280, 1.10240, 1.10250),
        m15(m15_day + timedelta(minutes=75), 1.10250, 1.10660, 1.10240, 1.10650),   # TP без торкання L
        m15(m15_day + timedelta(minutes=90), 1.10650, 1.10660, 1.10600, 1.10620),
    ]
    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store)
    assert result.trades == []
    assert result.rejected_counts.get("order_tp_before_fill", 0) >= 1
