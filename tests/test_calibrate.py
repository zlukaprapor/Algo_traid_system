"""Етап 4 — тести backtest/calibrate.py.

Більшість тестів — на чистих функціях і на оркестрації з ПІДМІНЕНИМ бектестом
(`backtest_fn`), щоб результат був детермінованим і не залежав від того, чи
дасть синтетичний ряд реальні сигнали. Окремо — смоук на справжньому
`run_backtest` (без падіння, навіть якщо угод 0)."""
import random
import re
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from backtest import calibrate as cal
from backtest.engine import ClosedTrade
from config.symbol_configs import DEFAULT_CONFIG_PATH, AppConfig
from data.loader import Bar
from state.store import StateStore

TZ = timezone(timedelta(hours=2))


# ------------------------------------------------------------------ хелпери

def bar(dt: datetime, tf: str, price: float = 1.1, symbol: str = "EURUSD") -> Bar:
    return Bar(symbol=symbol, timeframe=tf, bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"), bar_time_dt=dt,
               open=price, high=price + 0.0005, low=price - 0.0005, close=price, tick_volume=1, spread=1, real_volume=0)


def daily_data(days: int, symbol: str = "EURUSD", start=datetime(2025, 1, 1, tzinfo=TZ)) -> cal.SymbolData:
    """По одному H1 і одному M15 бару на добу — достатньо для нарізки вікон."""
    h1 = [bar(start + timedelta(days=d), "H1", symbol=symbol) for d in range(days)]
    m15 = [bar(start + timedelta(days=d), "M15", symbol=symbol) for d in range(days)]
    return {symbol: (h1, m15)}


def trade(pnl: float, t: str = "2025.01.01T00:00", symbol: str = "EURUSD", level_strength: float = 5.0,
          impulse: float = 2.0, approach: str = "neutral", rr: float = 3.0) -> ClosedTrade:
    return ClosedTrade(
        symbol=symbol, direction=1, signal_type="rebound", entry_bar_time=t, entry_price=1.1, stop_loss=1.09,
        take_profit=1.13, exit_bar_time=t, exit_price=1.1, exit_reason="take_profit" if pnl > 0 else "stop_loss",
        rr_planned=rr, pnl_r=pnl, ml_probability=0.5, tau=0.2,
        level_strength=level_strength, impulse_strength=impulse, approach_bias=approach,
    )


def settings() -> cal.CalibrationSettings:
    return cal.CalibrationSettings(
        train_days=100, test_days=50, step_days=50, warmup_days=10, min_train_trades=5, min_oos_trades=5,
        max_strength_evals=60,
    )


@pytest.fixture
def config():
    return AppConfig.load(DEFAULT_CONFIG_PATH)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.db")
    yield s
    s.close()


@pytest.fixture
def config_copy(tmp_path):
    """Копія settings.yaml у tmp — щоб тести запису не чіпали справжній файл."""
    dst = tmp_path / "cfg" / "settings.yaml"
    dst.parent.mkdir()
    shutil.copy(DEFAULT_CONFIG_PATH, dst)
    return AppConfig.load(dst)


# ------------------------------------------------------------------ метрики

def test_expectancy_sharpe_basic():
    assert cal.expectancy([1, -1, 2]) == pytest.approx(2 / 3)
    assert cal.expectancy([]) == 0.0
    assert cal.sharpe([1.0]) == 0.0
    assert cal.sharpe([1.0, 1.0, 1.0]) == 0.0          # нульова дисперсія
    assert cal.sharpe([1.0, -1.0, 2.0]) > 0


def test_objective_value_dispatch():
    ts = [trade(3.0), trade(-1.0), trade(-1.0)]
    assert cal.objective_value(ts, "total_r") == pytest.approx(1.0)
    assert cal.objective_value(ts, "expectancy") == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        cal.objective_value(ts, "nonsense")


def test_top_fraction_expectancy():
    pnls = [3.0, -1.0, -1.0, 3.0]
    scores = [0.9, 0.1, 0.2, 0.8]                       # топ-50% = угоди 0 і 3
    assert cal.top_fraction_expectancy(pnls, scores, 0.5) == pytest.approx(3.0)
    assert cal.top_fraction_expectancy(pnls, scores, 1.0) == pytest.approx(1.0)
    assert cal.top_fraction_expectancy([], [], 0.5) is None
    assert cal.top_fraction_expectancy([2.0], [0.3], 0.1) == 2.0   # щонайменше одна угода


# ------------------------------------------------------------------ вікна

def test_make_folds_test_strictly_after_train_and_no_overlap():
    first = datetime(2025, 1, 1, tzinfo=TZ)
    last = first + timedelta(days=400)
    folds = cal.make_folds(first, last, train_days=100, test_days=50, step_days=50)
    assert len(folds) == 6                               # (400-150)/50 + 1
    for f in folds:
        assert f.train_end == f.test_start and f.test_end > f.test_start
        assert f.test_end <= last
    for a, b in zip(folds, folds[1:]):
        assert b.test_start >= a.test_end                # тестові відрізки не перетинаються (step == test_days)


def test_make_folds_too_short_history_gives_no_folds():
    first = datetime(2025, 1, 1, tzinfo=TZ)
    assert cal.make_folds(first, first + timedelta(days=100), 100, 50, 50) == []


def test_slice_bars_is_causal():
    data = daily_data(60)
    h1, m15 = data["EURUSD"]
    start, end = h1[30].bar_time_dt, h1[40].bar_time_dt
    h1s, m15s = cal.slice_bars(h1, m15, start, end, warmup_days=5)
    assert all(b.bar_time_dt < end for b in h1s + m15s)             # нічого з майбутнього
    assert min(b.bar_time_dt for b in m15s) == start
    assert min(b.bar_time_dt for b in h1s) == start - timedelta(days=5)   # warmup-історія є
    assert len(m15s) == 10


# ------------------------------------------------------------------ сітки і пошук

def test_simplex_grid_size_and_sums():
    grid = cal.simplex_grid(cal.SCORING_KEYS, 0.1)
    assert len(grid) == 286                              # C(13,3)
    assert all(abs(sum(w.values()) - 1.0) < 1e-9 for w in grid)
    with pytest.raises(ValueError):
        cal.simplex_grid(cal.SCORING_KEYS, 0.3)


def test_fit_scoring_weights_finds_predictive_component(config):
    # impulse_strength повністю визначає результат: сильний імпульс -> виграш, слабкий -> програш
    trades = [trade(3.0, impulse=3.0) for _ in range(10)] + [trade(-1.0, impulse=0.3) for _ in range(10)]
    cur = {"level_strength": 0.4, "impulse_strength": 0.3, "approach_bias": 0.2, "rr_bonus": 0.1}
    best, val, note = cal.fit_scoring_weights(trades, config, cur, settings())
    assert note == "ok"
    assert val == pytest.approx(3.0)                     # топ-50% — самі виграші
    assert best["impulse_strength"] > 0                  # без impulse-компоненти вгадати неможливо


def test_fit_scoring_weights_tie_prefers_current(config):
    # усі угоди однакові -> усі ваги дають однакову метрику -> лишаємо поточні
    trades = [trade(1.0) for _ in range(10)]
    cur = {"level_strength": 0.4, "impulse_strength": 0.3, "approach_bias": 0.2, "rr_bonus": 0.1}
    best, _, _ = cal.fit_scoring_weights(trades, config, cur, settings())
    assert best == cur


def test_fit_scoring_weights_skips_when_too_few_trades(config):
    cur = {"level_strength": 0.4, "impulse_strength": 0.3, "approach_bias": 0.2, "rr_bonus": 0.1}
    best, val, note = cal.fit_scoring_weights([trade(1.0)] * 2, config, cur, settings())
    assert best == cur and val is None and note.startswith("skip")


def test_optimize_strength_weights_finds_optimum_and_respects_budget():
    start = {"touches": 1.0, "false_breakouts": 1.5, "paranormal": 1.0, "historical": 0.5, "mirror": 0.5}
    grid = {"false_breakouts": [0.5, 1.0, 1.5, 2.0, 3.0], "paranormal": [0.0, 1.0, 2.0]}
    calls = []

    def ev(w):
        calls.append(dict(w))
        return -(w["false_breakouts"] - 3.0) ** 2 - (w["paranormal"] - 0.0) ** 2

    best, val, n = cal.optimize_strength_weights(ev, start, grid, max_passes=2, max_evals=100)
    assert best["false_breakouts"] == 3.0 and best["paranormal"] == 0.0
    assert best["touches"] == 1.0                        # якір не чіпається
    assert n == len(calls)                               # кеш: жодна комбінація не рахується двічі
    assert len({tuple(sorted(c.items())) for c in calls}) == len(calls)

    _, _, n_capped = cal.optimize_strength_weights(ev, start, grid, max_passes=5, max_evals=3)
    assert n_capped == 3                                 # жорстка межа бектестів


def test_optimize_strength_weights_none_on_start_means_no_change():
    start = {"touches": 1.0, "false_breakouts": 1.5, "paranormal": 1.0, "historical": 0.5, "mirror": 0.5}
    best, val, n = cal.optimize_strength_weights(lambda w: None, start, {"mirror": [0.0, 1.0]}, 2, 50)
    assert best == start and val is None and n == 1


# ------------------------------------------------------------------ застарілість (DoD)

def test_staleness_falling_expectancy_raises_flag():
    healthy = [1.5, -1.0, 2.0, -1.0, 1.0] * 6            # expectancy +0.5
    decaying = [-1.0, -1.0, 0.5, -1.0, -1.0] * 6         # expectancy -0.8
    series = healthy + decaying                          # ковзне вікно 30 -> лише спад
    res = cal.evaluate_staleness(series, window=30, min_expectancy=0.0)
    assert res.stale and res.expectancy < 0

    res_ok = cal.evaluate_staleness(healthy, window=30, min_expectancy=0.0)
    assert not res_ok.stale and res_ok.expectancy > 0


def test_staleness_uses_only_last_window_trades():
    series = [-1.0] * 40 + [2.0] * 30                    # старий спад давно позаду
    assert not cal.evaluate_staleness(series, 30, 0.0).stale


def test_staleness_not_raised_on_insufficient_history():
    res = cal.evaluate_staleness([-1.0] * 10, window=30, min_expectancy=0.0)
    assert not res.stale and res.expectancy is None and "insufficient" in res.reason


def test_staleness_flag_roundtrip_in_store(store):
    cal.set_staleness_flag(store, cal.StalenessResult(True, 30, -0.5, -0.4, 0.0, "why"))
    assert store.get_runtime_flag(cal.FLAG_RECALIBRATION_NEEDED) == "1"
    assert store.get_runtime_flag(cal.FLAG_RECALIBRATION_REASON) == "why"
    cal.set_staleness_flag(store, cal.StalenessResult(False, 30, 0.5, 0.4, 0.0, "fine"))
    assert store.get_runtime_flag(cal.FLAG_RECALIBRATION_NEEDED) == "0"


# ------------------------------------------------------------------ каданс

def test_calibration_due_never_calibrated(store):
    due, why = cal.calibration_due(store, settings())
    assert due and why == "never_calibrated"


def test_calibration_due_by_days_and_by_trades(store):
    cs = cal.CalibrationSettings(cadence_days=30, cadence_trades=3)
    now = datetime(2026, 9, 29, tzinfo=timezone.utc)
    last = now - timedelta(days=10)
    store.set_runtime_flag(cal.FLAG_LAST_CALIBRATION_AT, last.isoformat(timespec="seconds"))

    assert cal.calibration_due(store, cs, now)[0] is False        # 10 днів, 0 угод

    for i in range(3):                                            # 3 виконані угоди після калібрування
        store.record_order_written("EURUSD", f"2026.09.2{i}T10:00")
        store.resolve_order_ack("EURUSD", f"2026.09.2{i}T10:00", "executed", ticket=i)
    due, why = cal.calibration_due(store, cs, now)
    assert due and "cadence_trades" in why

    due_days, why_days = cal.calibration_due(store, cs, now + timedelta(days=25))
    assert due_days and "cadence_days" in why_days


# ------------------------------------------------------------------ конфіг і версії

def test_with_overrides_does_not_mutate_original(config):
    new = config.with_overrides({("levels", "strength_weights"): {**config.get("levels", "strength_weights"), "mirror": 9.0}})
    assert new.get("levels", "strength_weights")["mirror"] == 9.0
    assert config.get("levels", "strength_weights")["mirror"] == 0.5


def test_render_settings_text_preserves_comments_and_updates_values():
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    strength = {"touches": 1.0, "false_breakouts": 2.0, "paranormal": 0.5, "historical": 0.0, "mirror": 1.0}
    scoring = {"level_strength": 0.1, "impulse_strength": 0.5, "approach_bias": 0.3, "rr_bonus": 0.1}
    out = cal.render_settings_text(text, strength, scoring, "2026-09-29_v1")
    parsed = yaml.safe_load(out)
    assert parsed["version"] == "2026-09-29_v1"
    assert parsed["levels"]["strength_weights"] == strength
    assert parsed["scoring"]["weights"] == scoring
    assert out.count("#") == text.count("#")                                      # коментарі на місці
    assert parsed["risk"] == yaml.safe_load(text)["risk"]                          # решта не зачеплена
    assert parsed["calibration"] == yaml.safe_load(text)["calibration"]


def test_render_settings_text_raises_when_pattern_missing():
    with pytest.raises(ValueError):
        cal.render_settings_text('version: "x"\nlevels:\n  eps_points: 1\n', {}, {}, "v")


def test_next_version_increments_within_day(store):
    d = date(2026, 9, 29)
    assert cal.next_version(store, d) == "2026-09-29_v1"
    store.record_config_version("2026-09-29_v1", "h1")
    store.record_config_version("2026-09-29_v2", "h2")
    store.record_config_version("2026-09-28_v7", "h3")
    assert cal.next_version(store, d) == "2026-09-29_v3"


def test_write_new_config_version_archives_old_and_records_hash(config_copy, store):
    old_version, old_text = config_copy.version, config_copy.source_path.read_text(encoding="utf-8")
    strength = {"touches": 1.0, "false_breakouts": 2.0, "paranormal": 1.0, "historical": 0.5, "mirror": 0.5}
    scoring = dict(config_copy.get("scoring", "weights"))

    version, file_hash = cal.write_new_config_version(config_copy, strength, scoring, store, "test note", today=date(2030, 1, 15))

    assert version == "2030-01-15_v1" != old_version
    archive = config_copy.source_path.parent / "versions" / f"settings_{old_version}.yaml"
    assert archive.read_text(encoding="utf-8") == old_text                 # стара версія не втрачена
    reloaded = AppConfig.load(config_copy.source_path)
    assert reloaded.version == version and reloaded.file_hash == file_hash
    assert reloaded.get("levels", "strength_weights")["false_breakouts"] == 2.0
    rows = {r["version"]: r for r in store.list_config_versions()}
    assert set(rows) == {old_version, version}
    assert rows[version]["file_hash"] == file_hash and rows[version]["note"] == "test note"
    assert store.get_runtime_flag(cal.FLAG_LAST_CALIBRATION_AT) is not None


# ------------------------------------------------------------------ walk-forward з підміненим бектестом

def make_fake_backtest(effect):
    """`effect(weights, is_train_like) -> pnl` — PnL кожної угоди залежить від
    ваги `false_breakouts`; по одній угоді на кожен M15-бар у вікні."""
    def fn(symbol, h1, m15, config):
        w = config.get("levels", "strength_weights")["false_breakouts"]
        return [trade(effect(w, b.bar_time_dt), t=b.bar_time_raw, symbol=symbol) for b in m15]
    return fn


def test_walk_forward_adopts_weights_that_improve_out_of_sample(config):
    # більша вага false_breakouts завжди краще — і на тренуванні, і поза вибіркою
    fn = make_fake_backtest(lambda w, dt: -1.0 + 0.5 * w)          # w=1.5 -> -0.25 ; w=3.0 -> +0.5
    out = cal.run_walk_forward(daily_data(400), config, settings(), fn)
    assert out.folds, "очікуємо хоча б один фолд"
    assert out.fitted_strength["false_breakouts"] == 3.0
    assert out.strength_adopted and out.adopted_strength["false_breakouts"] == 3.0
    assert out.oos["objective_new"] > out.oos["objective_old"]
    assert out.changed


def test_walk_forward_rejects_overfit_weights(config):
    # у тренувальних вікнах (перші 100 днів фолда) більше w краще, у тестових — гірше:
    # підгонка на тренуванні НЕ повинна бути прийнята
    def fn_split(symbol, h1, m15, cfg):
        w = cfg.get("levels", "strength_weights")["false_breakouts"]
        # визначаємо тест-вікно за розміром: тренувальне вікно 100 днів, тестове 50
        is_train = len(m15) >= 90
        return [trade((0.5 * w if is_train else -0.5 * w), t=b.bar_time_raw) for b in m15]

    out = cal.run_walk_forward(daily_data(400), config, settings(), fn_split)
    assert out.fitted_strength["false_breakouts"] == 3.0            # на тренуванні "виграє" 3.0
    assert not out.strength_adopted                                 # але поза вибіркою гірше
    assert out.adopted_strength == out.old_strength
    assert any("покращення поза вибіркою немає" in n for n in out.notes)


def test_walk_forward_without_folds_keeps_old_weights(config):
    fn = make_fake_backtest(lambda w, dt: 0.5 * w)
    out = cal.run_walk_forward(daily_data(60), config, settings(), fn)   # 60 днів < train+test
    assert out.folds == []
    assert not out.strength_adopted and out.adopted_strength == out.old_strength
    assert any("немає жодного фолда" in n for n in out.notes)


def test_walk_forward_require_oos_false_adopts_fitted(config):
    fn = make_fake_backtest(lambda w, dt: -1.0 + 0.5 * w)
    cs = cal.CalibrationSettings(**{**settings().__dict__, "require_oos_improvement": False})
    out = cal.run_walk_forward(daily_data(60), config, cs, fn)
    assert out.strength_adopted and out.adopted_strength["false_breakouts"] == 3.0


def test_walk_forward_no_trades_is_safe(config):
    out = cal.run_walk_forward(daily_data(400), config, settings(), lambda *a: [])
    assert not out.changed and out.oos["objective_old"] is None


def test_format_report_shows_old_fitted_adopted_side_by_side(config):
    fn = make_fake_backtest(lambda w, dt: -1.0 + 0.5 * w)
    out = cal.run_walk_forward(daily_data(400), config, settings(), fn)
    rep = cal.format_report(out, settings(), ["EURUSD"], "old_v", "new_v")
    assert "| levels.strength_weights.false_breakouts | 1.5 | 3 | 3 |" in rep
    assert "old_v -> new_v" in rep and "глобальні" in rep            # попередження про один символ


# ------------------------------------------------------------------ CLI (DoD) на фікстурних CSV

def write_csv(path: Path, tf: str, days: int, seed: int = 7, digits: int = 5) -> None:
    rnd = random.Random(seed)
    step = timedelta(minutes=15 if tf == "M15" else 60)
    t, price = datetime(2025, 1, 1), 1.10000
    rows = ["datetime,open,high,low,close,tick_volume,spread,real_volume"]
    for _ in range(int(days * 24 * 3600 / step.total_seconds())):
        o = price
        c = round(o + rnd.uniform(-0.0006, 0.0006), digits)
        h, l = round(max(o, c) + rnd.uniform(0, 0.0004), digits), round(min(o, c) - rnd.uniform(0, 0.0004), digits)
        rows.append(f"{t.strftime('%Y.%m.%dT%H:%M')},{o:.{digits}f},{h:.{digits}f},{l:.{digits}f},{c:.{digits}f},100,1,0")
        price, t = c, t + step
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture
def cli_env(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    text = re.sub(r'state_db: ".*"', f'state_db: "{tmp_path / "state.db"}"', text)
    text = re.sub(r'logs_dir: ".*"', f'logs_dir: "{tmp_path / "logs"}"', text)
    (cfg_dir / "settings.yaml").write_text(text, encoding="utf-8")
    files = tmp_path / "files"
    files.mkdir()
    write_csv(files / "EURUSD_H1.csv", "H1", days=200)
    write_csv(files / "EURUSD_M15.csv", "M15", days=200)
    return cfg_dir / "settings.yaml", files, tmp_path


def test_cli_runs_prints_old_and_new_and_writes_version(cli_env, capsys):
    cfg_path, files, tmp = cli_env
    old_version = AppConfig.load(cfg_path).version      # версія settings.yaml, з якої зроблено фікстуру
    fn = make_fake_backtest(lambda w, dt: -1.0 + 0.5 * w)
    rc = cal.main(["--config", str(cfg_path), "--files-dir", str(files), "--symbol", "EURUSD",
                   "--train-days", "60", "--test-days", "30", "--step-days", "30"], backtest_fn=fn)
    assert rc == 0
    out = capsys.readouterr().out
    assert "стара" in out and "підібрана" in out and "прийнята" in out       # старі й нові ваги поруч

    new_cfg = AppConfig.load(cfg_path)
    assert new_cfg.version != old_version
    store = StateStore(tmp / "state.db")
    try:
        versions = {r["version"] for r in store.list_config_versions()}
        assert new_cfg.version in versions and old_version in versions
        assert store.get_runtime_flag(cal.FLAG_RECALIBRATION_NEEDED) == "0"
    finally:
        store.close()
    assert (tmp / "logs" / f"calibration_{new_cfg.version}.md").exists()
    assert (cfg_path.parent / "versions" / f"settings_{old_version}.yaml").exists()


def test_cli_no_write_leaves_config_and_db_untouched(cli_env):
    cfg_path, files, tmp = cli_env
    before = cfg_path.read_text(encoding="utf-8")
    fn = make_fake_backtest(lambda w, dt: -1.0 + 0.5 * w)
    rc = cal.main(["--config", str(cfg_path), "--files-dir", str(files), "--symbol", "EURUSD", "--no-write",
                   "--train-days", "60", "--test-days", "30", "--step-days", "30"], backtest_fn=fn)
    assert rc == 0 and cfg_path.read_text(encoding="utf-8") == before
    store = StateStore(tmp / "state.db")
    try:
        assert store.list_config_versions() == []
    finally:
        store.close()


def test_cli_check_staleness_sets_flag(cli_env, capsys):
    cfg_path, files, tmp = cli_env
    bad = make_fake_backtest(lambda w, dt: -1.0)                       # стабільно збиткова система
    rc = cal.main(["--config", str(cfg_path), "--files-dir", str(files), "--symbol", "EURUSD", "--check-staleness",
                   "--train-days", "60"], backtest_fn=bad)
    assert rc == 0 and capsys.readouterr().out.startswith("ЗАСТАРІЛО")
    store = StateStore(tmp / "state.db")
    try:
        assert store.get_runtime_flag(cal.FLAG_RECALIBRATION_NEEDED) == "1"
    finally:
        store.close()


def test_cli_check_due(cli_env, capsys):
    cfg_path, _, _ = cli_env
    assert cal.main(["--config", str(cfg_path), "--check-due"]) == 0
    assert "ПОТРІБНО" in capsys.readouterr().out


def test_cli_unknown_symbol_returns_2(cli_env):
    cfg_path, files, _ = cli_env
    assert cal.main(["--config", str(cfg_path), "--files-dir", str(files), "--symbol", "NOPE"]) == 2


# ------------------------------------------------------------------ смоук на справжньому рушії

def test_default_backtest_fn_smoke_on_real_engine(config):
    """Справжній run_backtest на короткому випадковому ряді: головне — не падає
    і не чіпає жодного зовнішнього стану (0 угод — нормальний результат)."""
    rnd = random.Random(3)
    start = datetime(2025, 1, 1, tzinfo=TZ)
    price, h1, m15 = 1.1, [], []
    for i in range(24 * 12):
        o = price
        c = o + rnd.uniform(-0.0008, 0.0008)
        h1.append(Bar("EURUSD", "H1", (start + timedelta(hours=i)).strftime("%Y.%m.%dT%H:%M"), start + timedelta(hours=i),
                      o, max(o, c) + 0.0003, min(o, c) - 0.0003, c, 1, 1, 0))
        price = c
    for i in range(24 * 12 * 4):
        o = price
        c = o + rnd.uniform(-0.0003, 0.0003)
        dt = start + timedelta(minutes=15 * i)
        m15.append(Bar("EURUSD", "M15", dt.strftime("%Y.%m.%dT%H:%M"), dt, o, max(o, c) + 0.0001, min(o, c) - 0.0001, c, 1, 1, 0))
        price = c
    trades = cal.default_backtest_fn("EURUSD", h1, m15, config)
    assert isinstance(trades, list)
    assert all(isinstance(t, ClosedTrade) for t in trades)


# ------------------------------------------------------------------ дашборд читає прапорець

def test_dashboard_reads_recalibration_flag(store, tmp_path):
    from dashboard import data_access as da
    assert da.get_recalibration_flag(tmp_path / "missing.db") == (False, "")      # немає БД — не виняток
    assert da.get_recalibration_flag(store.db_path) == (False, "")                # немає ключа
    cal.set_staleness_flag(store, cal.StalenessResult(True, 30, -0.5, -0.4, 0.0, "rolling expectancy low"))
    assert da.get_recalibration_flag(store.db_path) == (True, "rolling expectancy low")


def test_memoize_backtest_caches_by_window_and_strength_weights(config):
    calls = []

    def counting(symbol, h1, m15, cfg):
        calls.append(1)
        return [trade(1.0, t=b.bar_time_raw) for b in m15]

    memo = cal.memoize_backtest(counting)
    h1, m15 = daily_data(30)["EURUSD"]
    other = config.with_overrides({("levels", "strength_weights"): {**config.get("levels", "strength_weights"), "mirror": 2.0}})

    a = memo("EURUSD", h1, m15, config)
    assert memo("EURUSD", h1, m15, config) is a and len(calls) == 1          # те саме вікно і ваги — з кешу
    memo("EURUSD", h1, m15, other)
    assert len(calls) == 2                                                    # інші ваги — новий бектест
    memo("EURUSD", h1, m15[:20], config)
    assert len(calls) == 3                                                    # інше вікно — новий бектест
    memo("GBPJPY", h1, m15, config)
    assert len(calls) == 4                                                    # інший символ — новий бектест


def test_walk_forward_result_identical_with_and_without_cache_layer(config):
    inner = make_fake_backtest(lambda w, dt: -1.0 + 0.5 * w)
    a = cal.run_walk_forward(daily_data(400), config, settings(), inner)
    b = cal.run_walk_forward(daily_data(400), config, settings(), cal.memoize_backtest(inner))
    assert a.adopted_strength == b.adopted_strength and a.oos == b.oos
