from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from scoring.probability import (
    approach_alignment, compute_probability, normalize_impulse_strength,
    normalize_level_strength, normalize_rr,
)


def cfg():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def test_normalize_level_strength_clips_at_one():
    config = cfg()
    cap = config.get("scoring", "level_strength_norm_cap")
    assert normalize_level_strength(cap * 2, config) == 1.0
    assert normalize_level_strength(0, config) == 0.0
    assert abs(normalize_level_strength(cap / 2, config) - 0.5) < 1e-9


def test_normalize_impulse_strength_uses_impulse_k_strong():
    config = cfg()
    cap = config.get("confirmation", "impulse_k_strong")
    assert normalize_impulse_strength(cap, config) == 1.0
    assert normalize_impulse_strength(0, config) == 0.0


def test_approach_alignment_matches_reversal_signals():
    assert approach_alignment("rebound_likely", "rebound") == 1.0
    assert approach_alignment("breakout_likely", "rebound") == 0.0
    assert approach_alignment("neutral", "rebound") == 0.5
    assert approach_alignment("rebound_likely", "false_breakout_2bar") == 1.0


def test_approach_alignment_matches_breakout_signal():
    assert approach_alignment("breakout_likely", "breakout") == 1.0
    assert approach_alignment("rebound_likely", "breakout") == 0.0
    assert approach_alignment("neutral", "breakout") == 0.5


def test_normalize_rr_scales_between_min_and_cap():
    config = cfg()
    rr_min = config.risk_param("EURUSD", "rr_min")
    cap = config.get("scoring", "rr_norm_cap")
    assert normalize_rr(rr_min, config, "EURUSD") == 0.0
    assert normalize_rr(cap, config, "EURUSD") == 1.0
    assert normalize_rr(cap * 2, config, "EURUSD") == 1.0


def test_compute_probability_bounds_and_tau():
    config = cfg()
    result = compute_probability(
        level_strength=5.0, impulse_strength=2.5, approach_bias="breakout_likely",
        signal_type="breakout", rr=6.0, config=config, symbol="EURUSD",
    )
    assert 0.0 <= result.ml_probability <= 1.0
    assert abs(result.tau - 1.0 / (1.0 + 5.0)) < 1e-9
    assert set(result.components) == {"level_strength", "impulse_strength", "approach_bias", "rr_bonus"}


def test_compute_probability_best_case_near_one():
    config = cfg()
    cap_level = config.get("scoring", "level_strength_norm_cap")
    cap_impulse = config.get("confirmation", "impulse_k_strong")
    cap_rr = config.get("scoring", "rr_norm_cap")
    result = compute_probability(
        level_strength=cap_level, impulse_strength=cap_impulse, approach_bias="breakout_likely",
        signal_type="breakout", rr=cap_rr, config=config, symbol="EURUSD",
    )
    assert abs(result.ml_probability - 1.0) < 1e-9


def test_compute_probability_worst_case_near_zero():
    config = cfg()
    result = compute_probability(
        level_strength=0.0, impulse_strength=0.0, approach_bias="rebound_likely",
        signal_type="breakout", rr=config.risk_param("EURUSD", "rr_min"),
        config=config, symbol="EURUSD",
    )
    assert abs(result.ml_probability - 0.0) < 1e-9
