from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from filters.session_filter import is_session_blocked


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def test_gbpjpy_blocked_inside_asian_window():
    config = cfg()
    assert is_session_blocked("GBPJPY", "2026.09.17T22:30", config) is True
    assert is_session_blocked("GBPJPY", "2026.09.17T00:30", config) is True  # після півночі


def test_gbpjpy_not_blocked_outside_window():
    config = cfg()
    assert is_session_blocked("GBPJPY", "2026.09.17T10:00", config) is False


def test_gbpjpy_boundary_start_inclusive_end_exclusive():
    config = cfg()
    assert is_session_blocked("GBPJPY", "2026.09.17T21:00", config) is True
    assert is_session_blocked("GBPJPY", "2026.09.17T01:00", config) is False


def test_symbol_without_block_windows_never_blocked():
    config = cfg()
    assert is_session_blocked("EURUSD", "2026.09.17T22:30", config) is False


def test_unlisted_symbol_never_blocked():
    config = cfg()
    assert is_session_blocked("USDCAD", "2026.09.17T22:30", config) is False
