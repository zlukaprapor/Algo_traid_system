from datetime import datetime, timedelta

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from signals.confirmation import compute_adr, confirm_signal
from signals.pattern_classifier import PatternCandidate


def h1(dt, o, h, l, c) -> Bar:
    return Bar(symbol="EURUSD", timeframe="H1", bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def m15(dt, o, h, l, c) -> Bar:
    return Bar(symbol="EURUSD", timeframe="M15", bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def make_h1_history(n_days: int, daily_range: float, base=datetime(2026, 1, 1)) -> list[Bar]:
    """n_days повних днів по 1 H1-бару на день, кожен з діапазоном daily_range."""
    bars = []
    price = 1.1000
    for d in range(n_days):
        dt = base + timedelta(days=d)
        bars.append(h1(dt, price, price + daily_range, price, price + daily_range / 2))
    return bars


def test_compute_adr_averages_daily_ranges():
    h1_bars = make_h1_history(n_days=14, daily_range=0.0100)
    reference_dt = datetime(2026, 1, 20)  # після всієї історії
    adr = compute_adr(h1_bars, reference_dt, period_days=14)
    assert abs(adr - 0.0100) < 1e-9


def test_compute_adr_excludes_future_bars():
    h1_bars = make_h1_history(n_days=5, daily_range=0.0050)
    # додаємо "майбутній" день з іншим діапазоном — не повинен впливати,
    # якщо reference_dt стоїть ДО нього
    h1_bars.append(h1(datetime(2026, 1, 10), 1.10, 1.20, 1.10, 1.15))  # величезний викид
    reference_dt = datetime(2026, 1, 6)  # до викиду
    adr = compute_adr(h1_bars, reference_dt, period_days=14)
    assert abs(adr - 0.0050) < 1e-9


def _candidate(signal_index: int, bar_time="2026.01.06T00:15") -> PatternCandidate:
    return PatternCandidate(
        level_id=1, level_price=1.1500, level_type="resistance",
        signal_type="breakout", direction=1, touch_index=signal_index - 1,
        signal_index=signal_index, bar_time=bar_time,
    )


def test_confirm_signal_confirmed_within_window():
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    base = datetime(2026, 1, 6, 0, 0)
    m15_bars = [
        m15(base, 1.1500, 1.1510, 1.1495, 1.1500),               # i
        m15(base + timedelta(minutes=15), 1.1500, 1.1760, 1.1495, 1.1750),  # i+1: сильний імпульс
    ]
    adr = 0.0100  # k_min=2.0 -> поріг імпульсу 0.02, тут |1.1750-1.1500|=0.025
    cand = _candidate(signal_index=0)
    result = confirm_signal(cand, m15_bars, adr, config)
    assert result.status == "confirmed"
    assert result.impulse_strength >= config.get("confirmation", "impulse_k_min")


def test_confirm_signal_weak_after_window_closed():
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    base = datetime(2026, 1, 6, 0, 0)
    w = config.get("confirmation", "confirmation_window_bars")
    m15_bars = [m15(base + timedelta(minutes=15 * k), 1.1500, 1.1502, 1.1499, 1.1501) for k in range(w + 2)]
    adr = 0.0100
    cand = _candidate(signal_index=0)
    result = confirm_signal(cand, m15_bars, adr, config)
    assert result.status == "weak_confirmation"


def test_confirm_signal_pending_when_window_not_closed():
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    base = datetime(2026, 1, 6, 0, 0)
    m15_bars = [
        m15(base, 1.1500, 1.1502, 1.1499, 1.1501),
        m15(base + timedelta(minutes=15), 1.1501, 1.1503, 1.1500, 1.1502),
    ]
    adr = 0.0100
    cand = _candidate(signal_index=0)
    result = confirm_signal(cand, m15_bars, adr, config)
    assert result.status == "pending"


def test_confirm_signal_no_adr():
    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    base = datetime(2026, 1, 6, 0, 0)
    m15_bars = [m15(base, 1.15, 1.1502, 1.1499, 1.1501), m15(base + timedelta(minutes=15), 1.15, 1.16, 1.14, 1.155)]
    cand = _candidate(signal_index=0)
    result = confirm_signal(cand, m15_bars, adr=0.0, config=config)
    assert result.status == "weak_confirmation"
    assert result.reason == "adr_unavailable"
