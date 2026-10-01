import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from levels.level_engine import (
    average_bar_size, build_levels_offline, compute_strength, identify_levels,
    is_paranormal_bar, record_false_breakout, update_on_new_h1_bar,
)
from state.store import StateStore


def make_bar(dt: datetime, o, h, l, c, symbol="EURUSD", tf="H1") -> Bar:
    return Bar(
        symbol=symbol, timeframe=tf,
        bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"), bar_time_dt=dt,
        open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0,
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


def _resistance_touch_series(base: datetime, level: float, n_touches: int, spacing_hours: int = 24) -> list[Bar]:
    """Синтетична серія барів, що n разів торкається resistance на `level`
    зверху (high), не пробиваючи його, і між дотиками відкочується вниз."""
    bars = []
    t = base
    for i in range(n_touches):
        bars.append(make_bar(t, o=level - 0.0030, h=level, l=level - 0.0060, c=level - 0.0040))
        t += timedelta(hours=spacing_hours)
        # проміжний бар подалі від рівня, щоб не зливались у той самий кластер по m-вікну
        bars.append(make_bar(t, o=level - 0.0080, h=level - 0.0050, l=level - 0.0120, c=level - 0.0070))
        t += timedelta(hours=spacing_hours)
    return bars


def test_identify_levels_finds_resistance_with_enough_touches(config):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=4)
    candidates = identify_levels(bars, "EURUSD", config)
    resistances = [c for c in candidates if c.level_type == "resistance"]
    assert any(abs(c.price - 1.1500) < 1e-6 and len(c.touch_indices) >= 4 for c in resistances)


def test_identify_levels_rejects_below_min_touches(config):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=2)
    candidates = identify_levels(bars, "EURUSD", config)
    assert all(len(c.touch_indices) < 3 or abs(c.price - 1.1500) > 1e-6 for c in candidates) or not candidates


def test_paranormal_bar_detection(config):
    base = datetime(2026, 1, 1)
    bars = [make_bar(base + timedelta(hours=i), 1.10, 1.1010, 1.0990, 1.1000) for i in range(25)]
    # величезний бар в кінці — паранормальний відносно попередніх 20
    big = make_bar(base + timedelta(hours=25), 1.10, 1.1200, 1.0800, 1.1100)
    bars.append(big)
    idx = len(bars) - 1
    assert is_paranormal_bar(bars, idx, mult=2.0)
    assert not is_paranormal_bar(bars, 5, mult=2.0)


def test_compute_strength_uses_weights(config):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=4)
    candidates = identify_levels(bars, "EURUSD", config)
    target = next(c for c in candidates if c.level_type == "resistance")
    strength = compute_strength(target, candidates, config, "EURUSD")
    w = config.get("levels", "strength_weights")
    expected_min = w["touches"] * len(target.touch_indices)
    assert strength >= expected_min


def test_build_levels_offline_persists_to_store(config, store):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=4)
    candidates = build_levels_offline(bars, "EURUSD", config, store)
    assert len(candidates) > 0
    active = store.get_active_levels("EURUSD")
    assert len(active) == len(candidates)


def test_incremental_update_touches_existing_level(config, store):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=4)
    build_levels_offline(bars, "EURUSD", config, store)
    active_before = store.get_active_levels("EURUSD")
    resistance = next(
        r for r in active_before if r["level_type"] == "resistance" and abs(r["price"] - 1.1500) < 1e-6
    )
    touches_before = resistance["touches"]
    strength_before = resistance["strength"]

    new_bar = make_bar(bars[-1].bar_time_dt + timedelta(hours=24), o=1.1470, h=1.1500, l=1.1440, c=1.1460)
    extended_history = bars + [new_bar]
    update_on_new_h1_bar(extended_history, "EURUSD", config, store)

    active_after = store.get_active_levels("EURUSD")
    resistance_after = next(r for r in active_after if r["id"] == resistance["id"])
    assert resistance_after["touches"] == touches_before + 1
    assert resistance_after["strength"] > strength_before
    assert resistance_after["last_touch_time"] == new_bar.bar_time_raw


def test_incremental_update_skips_when_no_touch(config, store):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=4)
    build_levels_offline(bars, "EURUSD", config, store)
    active_before = store.get_active_levels("EURUSD")

    far_bar = make_bar(bars[-1].bar_time_dt + timedelta(hours=24), o=1.0000, h=1.0010, l=0.9990, c=1.0005)
    update_on_new_h1_bar(bars + [far_bar], "EURUSD", config, store)

    active_after = store.get_active_levels("EURUSD")
    for before, after in zip(active_before, active_after):
        assert before["touches"] == after["touches"]


def test_record_false_breakout_increments_strength(config, store):
    bars = _resistance_touch_series(datetime(2026, 1, 1), level=1.1500, n_touches=4)
    build_levels_offline(bars, "EURUSD", config, store)
    row = next(r for r in store.get_active_levels("EURUSD") if r["level_type"] == "resistance")
    w = config.get("levels", "strength_weights")

    record_false_breakout(row["id"], row["strength"], "2026.02.01T00:00", "EURUSD", config, store)

    updated = next(r for r in store.get_active_levels("EURUSD") if r["id"] == row["id"])
    assert updated["false_breakouts"] == row["false_breakouts"] + 1
    assert abs(updated["strength"] - (row["strength"] + w["false_breakouts"])) < 1e-9


def test_pruning_trims_excess_levels(config, store):
    # штучно вставляємо більше рівнів, ніж max_active_levels_per_symbol
    max_count = config.get("levels", "max_active_levels_per_symbol")
    for i in range(max_count + 5):
        store.insert_level(
            "EURUSD", price=1.0 + i * 0.01, level_type="resistance", strength=float(i),
            touches=3, false_breakouts=0, is_paranormal=False,
            first_touch_time="2026.01.01T00:00", last_touch_time="2026.01.01T00:00",
        )
    removed = store.trim_excess_active_levels("EURUSD", max_count)
    assert removed == 5
    assert len(store.get_active_levels("EURUSD")) == max_count


# ---- refresh_levels (Етап 6) ----

def _zone_history(base: datetime, level: float, n_touches: int = 6) -> list[Bar]:
    return _resistance_touch_series(base, level, n_touches)


def _refresh_config(config: AppConfig, **levels) -> AppConfig:
    return config.with_overrides({("levels", k): v for k, v in levels.items()})


def test_refresh_adds_levels_in_new_price_zone(config, store):
    """Історія спершу в зоні 1.10, потім ціна пішла в 1.20 — без refresh біля нової ціни рівнів немає."""
    from levels.level_engine import refresh_levels
    base = datetime(2025, 1, 1)
    old = _zone_history(base, 1.1000)
    new = _zone_history(old[-1].bar_time_dt + timedelta(hours=1), 1.2000)
    history = old + new
    cfg = _refresh_config(config, max_distance_pct=0.0)

    build_levels_offline(old, "EURUSD", cfg, store)
    assert not any(abs(r["price"] - 1.2000) < 0.02 for r in store.get_active_levels("EURUSD"))

    stats = refresh_levels(history, "EURUSD", cfg, store)
    prices = [r["price"] for r in store.get_active_levels("EURUSD")]
    assert stats["inserted"] >= 1
    assert any(abs(p - 1.2000) < 0.005 for p in prices)


def test_refresh_does_not_duplicate_existing_level(config, store):
    from levels.level_engine import refresh_levels
    hist = _zone_history(datetime(2025, 1, 1), 1.1000)
    cfg = _refresh_config(config, max_distance_pct=0.0)
    build_levels_offline(hist, "EURUSD", cfg, store)
    before = len(store.get_active_levels("EURUSD"))
    stats = refresh_levels(hist, "EURUSD", cfg, store)
    assert stats["inserted"] == 0
    assert len(store.get_active_levels("EURUSD")) == before


def test_refresh_archives_levels_too_far_from_price(config, store):
    from levels.level_engine import refresh_levels
    base = datetime(2025, 1, 1)
    old = _zone_history(base, 1.1000)
    new = _zone_history(old[-1].bar_time_dt + timedelta(hours=1), 1.2000)
    cfg = _refresh_config(config, max_distance_pct=0.03)
    build_levels_offline(old, "EURUSD", cfg, store)

    stats = refresh_levels(old + new, "EURUSD", cfg, store)
    prices = [r["price"] for r in store.get_active_levels("EURUSD")]
    assert stats["archived_far"] >= 1
    assert prices and all(abs(p - 1.2000) <= 0.03 * 1.2 for p in prices)


def test_refresh_disabled_by_default_in_update_when_zero(config, store):
    hist = _zone_history(datetime(2025, 1, 1), 1.1000)
    cfg = _refresh_config(config, refresh_every_h1_bars=0)
    build_levels_offline(hist, "EURUSD", cfg, store)
    n = len(store.get_active_levels("EURUSD"))
    update_on_new_h1_bar(hist, "EURUSD", cfg, store)
    assert len(store.get_active_levels("EURUSD")) == n
