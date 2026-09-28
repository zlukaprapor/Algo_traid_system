from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH


def test_load_default_config():
    cfg = AppConfig.load(DEFAULT_CONFIG_PATH)
    assert cfg.version
    assert "EURUSD" in cfg.symbols
    assert "GBPJPY" in cfg.symbols
    assert "XAUUSD" in cfg.symbols


def test_symbol_point_size_and_digits():
    cfg = AppConfig.load(DEFAULT_CONFIG_PATH)
    eur = cfg.symbol("EURUSD")
    assert eur.point_size == 0.00001
    assert eur.digits == 5
    xau = cfg.symbol("XAUUSD")
    assert xau.point_size == 0.01


def test_price_delta_conversion():
    cfg = AppConfig.load(DEFAULT_CONFIG_PATH)
    eur = cfg.symbol("EURUSD")
    assert abs(eur.price_delta(150) - 0.0015) < 1e-12


def test_risk_param_symbol_override():
    cfg = AppConfig.load(DEFAULT_CONFIG_PATH)
    # глобальний risk.sl_calc_pct_max = 0.002, XAUUSD перекриває на 0.003
    assert cfg.risk_param("XAUUSD", "sl_calc_pct_max") == 0.003
    assert cfg.risk_param("EURUSD", "sl_calc_pct_max") == 0.002


def test_unknown_symbol_raises():
    cfg = AppConfig.load(DEFAULT_CONFIG_PATH)
    try:
        cfg.symbol("BTCUSD")
        assert False, "мало кинути KeyError"
    except KeyError:
        pass
