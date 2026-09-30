import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from signals.pattern_classifier import (
    PatternCandidate, classify_pattern, classify_with_tie_break,
    compute_approach_bias, resolve_tie_break,
)
from state.store import StateStore

EPS = 0.00005  # 5 points at 0.00001 point_size


def mb(dt, o, h, l, c) -> Bar:
    return Bar(symbol="EURUSD", timeframe="M15", bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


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


T0 = datetime(2026, 3, 1, 12, 0)
LEVEL = 1.1500  # resistance


def bars_from_closes(spec: list[tuple[float, float, float, float]]) -> list[Bar]:
    """spec: list of (open, high, low, close), 15хв крок."""
    out = []
    t = T0
    for o, h, l, c in spec:
        out.append(mb(t, o, h, l, c))
        t += timedelta(minutes=15)
    return out


def test_breakout_confirmed(config, store):
    # бар i закривається вище L+eps, i+1 теж закривається вище L
    bars = bars_from_closes([
        (1.1490, 1.1520, 1.1485, 1.1510),   # i: close > L+eps -> breakout candidate
        (1.1510, 1.1530, 1.1505, 1.1515),   # i+1: close > L -> confirmed breakout
    ])
    cand = classify_pattern(bars, 0, level_id=1, level_price=LEVEL, level_type="resistance",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is not None
    assert cand.signal_type == "breakout"
    assert cand.direction == 1


def test_false_breakout_2bar(config, store):
    bars = bars_from_closes([
        (1.1490, 1.1520, 1.1485, 1.1510),   # i: close > L -> trapped above
        (1.1510, 1.1512, 1.1470, 1.1480),   # i+1: close < L -> reversal
    ])
    cand = classify_pattern(bars, 0, level_id=1, level_price=LEVEL, level_type="resistance",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is not None
    assert cand.signal_type == "false_breakout_2bar"
    assert cand.direction == -1


def test_false_breakout_nbar(config, store):
    bars = bars_from_closes([
        (1.1490, 1.1520, 1.1485, 1.1510),   # i: close > L (n=1 held)
        (1.1510, 1.1525, 1.1505, 1.1512),   # i+1: close > L (n=2 held)
        (1.1512, 1.1518, 1.1470, 1.1480),   # i+2: close < L -> reversal after n=2
    ])
    cand = classify_pattern(bars, 0, level_id=1, level_price=LEVEL, level_type="resistance",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is not None
    assert cand.signal_type == "false_breakout_nbar"
    assert cand.nbar_n == 2
    assert cand.direction == -1


def test_false_breakout_1bar(config, store):
    bars = bars_from_closes([
        (1.1490, 1.1510, 1.1485, 1.1495),   # i: H_i > L, C_i <= L -> immediate reject
    ])
    cand = classify_pattern(bars, 0, level_id=1, level_price=LEVEL, level_type="resistance",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is not None
    assert cand.signal_type == "false_breakout_1bar"
    assert cand.direction == -1


def test_rebound_confirmed(config, store):
    bars = bars_from_closes([
        (1.1480, 1.1498, 1.1470, 1.1490),   # i: H_i <= L+eps, didn't break
        (1.1490, 1.1495, 1.1460, 1.1470),   # i+1: close < close_i -> rebound confirmed
    ])
    cand = classify_pattern(bars, 0, level_id=1, level_price=LEVEL, level_type="resistance",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is not None
    assert cand.signal_type == "rebound"
    assert cand.direction == -1


def test_rebound_reset_advances_stage(config, store):
    # i+1 close >= close_i -> модель зламана, прогрес BSU -> BPU1
    level_id = store.insert_level(
        "EURUSD", price=LEVEL, level_type="resistance", strength=1.0,
        touches=3, false_breakouts=0, is_paranormal=False,
        first_touch_time="2026.01.01T00:00", last_touch_time="2026.01.01T00:00",
    )
    bars = bars_from_closes([
        (1.1480, 1.1498, 1.1470, 1.1490),
        (1.1490, 1.1500, 1.1485, 1.1495),   # close_next(1.1495) >= close_i(1.1490) -> reset
    ])
    cand = classify_pattern(bars, 0, level_id=level_id, level_price=LEVEL, level_type="resistance",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is None
    assert store.get_rebound_stage("EURUSD", level_id) == "BPU1"


def test_support_mirror_breakout(config, store):
    support_level = 1.1400
    bars = bars_from_closes([
        (1.1410, 1.1415, 1.1380, 1.1390),   # close < L-eps -> breakout down candidate
        (1.1390, 1.1392, 1.1370, 1.1385),   # close_next < L -> confirmed breakout
    ])
    cand = classify_pattern(bars, 0, level_id=2, level_price=support_level, level_type="support",
                             eps=EPS, config=config, store=store, symbol="EURUSD")
    assert cand is not None
    assert cand.signal_type == "breakout"
    assert cand.direction == -1  # breakout support -> short


def test_approach_bias_squeeze(config):
    bars = bars_from_closes([
        (1.1470, 1.1475, 1.1465, 1.1470),   # i-2: |L-C|=0.0030
        (1.1480, 1.1485, 1.1475, 1.1480),   # i-1: |L-C|=0.0020
        (1.1490, 1.1495, 1.1485, 1.1493),   # i: |L-C|=0.0007
    ])
    bias = compute_approach_bias(bars, 2, LEVEL, "resistance", EPS)
    assert bias == "breakout_likely"


def test_approach_bias_high_bars_rebound(config):
    bars = bars_from_closes([
        (1.1470, 1.1475, 1.1465, 1.1470),
        (1.1470, 1.1475, 1.1465, 1.1470),
        (1.1470, 1.1499, 1.1440, 1.1495),   # величезний бар підходу -> rebound_likely
    ])
    bias = compute_approach_bias(bars, 2, LEVEL, "resistance", EPS, m=2)
    assert bias == "rebound_likely"


def test_tie_break_by_strength(config):
    c1 = PatternCandidate(level_id=1, level_price=1.15, level_type="resistance",
                           signal_type="breakout", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:15")
    c2 = PatternCandidate(level_id=2, level_price=1.14, level_type="support",
                           signal_type="rebound", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:15")
    result = resolve_tie_break([c1, c2], level_strengths={1: 5.0, 2: 2.0})
    assert result.accepted == [c1]
    assert result.rejected == [c2]


def test_tie_break_by_signal_reliability(config):
    c1 = PatternCandidate(level_id=1, level_price=1.15, level_type="resistance",
                           signal_type="false_breakout_1bar", direction=-1, touch_index=0, signal_index=0,
                           bar_time="2026.03.01T12:15")
    c2 = PatternCandidate(level_id=2, level_price=1.14, level_type="support",
                           signal_type="false_breakout_2bar", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:15")
    result = resolve_tie_break([c1, c2], level_strengths={1: 3.0, 2: 3.0})
    assert result.accepted == [c2]  # false_breakout_2bar надійніший за 1bar


def test_tie_break_full_ambiguity_rejects_both(config):
    c1 = PatternCandidate(level_id=1, level_price=1.15, level_type="resistance",
                           signal_type="breakout", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:15")
    c2 = PatternCandidate(level_id=2, level_price=1.14, level_type="support",
                           signal_type="rebound", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:15")
    result = resolve_tie_break([c1, c2], level_strengths={1: 3.0, 2: 3.0})
    assert result.accepted == []
    assert result.reason == "ambiguous_candidates_same_bar"


def test_classify_with_tie_break_groups_by_bar_time():
    c1 = PatternCandidate(level_id=1, level_price=1.15, level_type="resistance",
                           signal_type="breakout", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:15")
    c2 = PatternCandidate(level_id=2, level_price=1.14, level_type="support",
                           signal_type="rebound", direction=1, touch_index=0, signal_index=1,
                           bar_time="2026.03.01T12:30")  # інший бар -> без конфлікту
    accepted = classify_with_tie_break([c1, c2], level_strengths={1: 3.0, 2: 3.0})
    assert set(accepted) == {c1, c2}


# --------------------------------------------------------------------
# Fix-крок 4: гейт близькості (signals.proximity_avg_bar_mult)
# --------------------------------------------------------------------

def _far_bars():
    """Ціна ~1.2000, рівень-resistance 1.1500 (за 500 пунктів ПІД ціною) — далека «атака»."""
    bars = [mb(T0 + timedelta(minutes=15 * k), 1.2000, 1.2004, 1.1996, 1.2001) for k in range(25)]
    bars.append(mb(T0 + timedelta(minutes=15 * 25), 1.2001, 1.2005, 1.1997, 1.2002))
    bars.append(mb(T0 + timedelta(minutes=15 * 26), 1.2002, 1.2006, 1.1998, 1.2003))
    return bars


def test_far_level_is_not_a_pattern_with_gate(config, store):
    from signals.pattern_classifier import is_bar_near_level
    bars = _far_bars()
    assert not is_bar_near_level(bars, 25, LEVEL, EPS, 2.0)
    lid = store.insert_level("EURUSD", LEVEL, "resistance", 5.0, 3, 0, False, "2026.02.01T00:00", "2026.02.20T00:00")
    assert classify_pattern(bars, 25, lid, LEVEL, "resistance", EPS, config, store, "EURUSD") is None


def test_gate_off_restores_literal_tz_behaviour(config, store):
    config._raw.setdefault("signals", {})["proximity_avg_bar_mult"] = 0
    bars = _far_bars()
    lid = store.insert_level("EURUSD", LEVEL, "support", 5.0, 3, 0, False, "2026.02.01T00:00", "2026.02.20T00:00")
    cand = classify_pattern(bars, 25, lid, LEVEL, "support", EPS, config, store, "EURUSD")
    # буквальне читання 11.3.2: «L_i >= L-ε» істинне й коли ціна за 500 пунктів НАД support -> фантомний rebound
    assert cand is not None and cand.signal_type == "rebound"


def test_far_level_does_not_advance_rebound_progress(config, store):
    bars = _far_bars()
    lid = store.insert_level("EURUSD", LEVEL, "resistance", 5.0, 3, 0, False, "2026.02.01T00:00", "2026.02.20T00:00")
    for i in range(25, 27):
        classify_pattern(bars, i, lid, LEVEL, "resistance", EPS, config, store, "EURUSD")
    assert store.get_rebound_stage("EURUSD", lid) is None


def test_bar_touching_level_is_near_and_close_bar_within_mult(config):
    from signals.pattern_classifier import is_bar_near_level
    bars = [mb(T0 + timedelta(minutes=15 * k), 1.1490, 1.1496, 1.1484, 1.1492) for k in range(22)]   # сер. бар = 12 пунктів... (0.0012)
    assert is_bar_near_level(bars, 21, 1.1494, EPS, 2.0)               # рівень усередині діапазону
    assert is_bar_near_level(bars, 21, 1.1510, EPS, 2.0)               # 14 пунктів від high < 2 x 0.0012
    assert not is_bar_near_level(bars, 21, 1.1530, EPS, 2.0)           # 34 пункти > 2 x 0.0012
    assert is_bar_near_level(bars, 21, 1.1530, EPS, 0)                 # mult=0 — гейт вимкнено
