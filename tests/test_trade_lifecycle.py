from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from decision.trade_lifecycle import bars_remaining, compute_deadline, is_expired


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def test_compute_deadline_adds_max_bars_times_15min():
    config = cfg()
    max_bars = config.get("trade_lifecycle", "max_bars_open")
    deadline = compute_deadline("2026.03.01T12:00", config)
    assert deadline.max_bars == max_bars
    # 20 барів * 15хв = 5 год -> 17:00
    hours = (max_bars * 15) // 60
    minutes = (max_bars * 15) % 60
    expected_hour = 12 + hours
    assert deadline.deadline_bar_time == f"2026.03.01T{expected_hour:02d}:{minutes:02d}"


def test_is_expired_true_at_or_after_deadline():
    config = cfg()
    deadline = compute_deadline("2026.03.01T12:00", config)
    assert is_expired(deadline.deadline_bar_time, deadline) is True
    assert is_expired("2026.03.02T00:00", deadline) is True


def test_is_expired_false_before_deadline():
    config = cfg()
    deadline = compute_deadline("2026.03.01T12:00", config)
    assert is_expired("2026.03.01T12:15", deadline) is False


def test_bars_remaining_counts_down():
    config = cfg()
    deadline = compute_deadline("2026.03.01T12:00", config)
    remaining_at_start = bars_remaining("2026.03.01T12:00", deadline)
    assert remaining_at_start == deadline.max_bars

    remaining_one_bar_later = bars_remaining("2026.03.01T12:15", deadline)
    assert remaining_one_bar_later == deadline.max_bars - 1

    remaining_after_deadline = bars_remaining(deadline.deadline_bar_time, deadline)
    assert remaining_after_deadline == 0
