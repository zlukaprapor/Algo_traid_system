"""Етап 2 — тести execution/runner.py (DoD: послідовність викликів Модулів 3->10,
відновлення стану після рестарту, осиротілий _order.csv, звірка закриття позиції)."""
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from execution import broker
from execution import runner as runner_mod
from decision.decision_engine import DecisionResult, Order
from execution.runner import PositionBook, ReconcileWorker, RuntimeControl, SymbolRunner, recover_state
from signals import pattern_classifier
from state.store import StateStore

SYMBOL = "EURUSD"


def bar(tf, dt, o=1.0990, h=1.0995, l=1.0985, c=1.0990) -> Bar:
    return Bar(symbol=SYMBOL, timeframe=tf, bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"),
               bar_time_dt=dt, open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def cfg() -> AppConfig:
    return AppConfig.load(DEFAULT_CONFIG_PATH)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state" / "test.db")
    yield s
    s.close()


def make_bars():
    t0 = datetime(2026, 3, 2, 9, 0)
    h1_bars = [bar("H1", datetime(2026, 3, 2, 6, 0)), bar("H1", datetime(2026, 3, 2, 7, 0))]
    m15_bars = [bar("M15", t0 + timedelta(minutes=15 * k)) for k in range(4)]
    return h1_bars, m15_bars


# --------------------------------------------------------------------
# SymbolRunner: послідовність викликів Модулів 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 -> 9.5 -> 12 -> 10
# --------------------------------------------------------------------

def _install_fakes(monkeypatch, calls):
    def rec(name, result=None, fn=None):
        def _f(*a, **k):
            calls.append(name)
            return fn(*a, **k) if fn else result
        return _f

    def fake_classify(bars, i, level_id, level_price, level_type, eps, config, store, symbol, max_nbar=None):
        calls.append("classify")
        if len(bars) == 3 and i == 2:      # сигнал на поточному (останньому) барі
            return pattern_classifier.PatternCandidate(
                level_id=level_id, level_price=level_price, level_type=level_type,
                signal_type="rebound", direction=-1, touch_index=1, signal_index=2,
                bar_time=bars[2].bar_time_raw,
            )
        return None

    orig_tie = pattern_classifier.resolve_tie_break
    m = monkeypatch.setattr
    m(pattern_classifier, "classify_pattern", fake_classify)
    m(pattern_classifier, "compute_approach_bias", rec("approach_bias", "neutral"))
    m(pattern_classifier, "resolve_tie_break", rec("tie_break", fn=orig_tie))
    m(pattern_classifier, "log_pattern_winner", rec("winner"))
    m(pattern_classifier, "log_no_pattern", rec("no_pattern"))

    conf = SimpleNamespace(status="confirmed", impulse_strength=2.5, reason="ok")
    stop = SimpleNamespace(sl=1.1010, delta_sl=0.0010, source="calculated", delta_calc=0.0010, delta_tech=0.0010)
    plan = SimpleNamespace(entry_price=1.1000, take_profit=1.0970, rr=3.0, accepted=True, reason="rr_ok")
    order = Order(symbol=SYMBOL, bar_time="2026.03.02T09:30", direction=-1, entry_price=1.1,
                  stop_loss=1.101, take_profit=1.097, ml_probability=0.6, tau=0.4,
                  signal_type="rebound", rr=3.0)

    m(runner_mod.confirmation, "compute_adr", rec("compute_adr", 0.0100))
    m(runner_mod.confirmation, "confirm_signal", rec("confirm_signal", conf))
    m(runner_mod.confirmation, "confirm_and_log", rec("confirm_and_log", conf))
    m(runner_mod.stop_engine, "compute_stop", rec("compute_stop", stop))
    m(runner_mod.entry_planner, "plan_entry_and_log", rec("plan_entry", plan))
    m(runner_mod.stop_engine, "check_atr_suitability", rec("atr", True))
    m(runner_mod.stop_engine, "is_new_local_extreme", rec("local_extreme", False))
    m(runner_mod.stop_engine, "check_gas_tank", rec("gas_tank", (0.5, True)))
    m(runner_mod.stop_engine, "log_stop_evaluation", rec("log_stop", (3.0, True)))
    m(runner_mod.trade_lifecycle, "compute_deadline_and_log", rec("lifecycle"))
    m(runner_mod.probability, "compute_probability_and_log",
      rec("probability", SimpleNamespace(ml_probability=0.6, tau=0.4)))
    m(runner_mod.trade_manager, "check_daily_limit_and_log",
      rec("daily", SimpleNamespace(allowed=True, risk_pct_to_allocate=0.0025)))
    m(runner_mod.portfolio_risk, "check_portfolio_limit_and_log", rec("portfolio", SimpleNamespace(allowed=True)))
    m(runner_mod.session_filter, "is_session_blocked_and_log", rec("session", False))
    m(runner_mod, "evaluate_signal_and_log",
      rec("decision", DecisionResult(True, "accepted", order, {})))


def test_m15_pipeline_call_order_and_dry_run(monkeypatch, store, tmp_path):
    store.insert_level(SYMBOL, 1.1000, "resistance", 5.0, 3, 0, False,
                       "2026.02.20T10:00", "2026.02.27T10:00")
    calls: list[str] = []
    _install_fakes(monkeypatch, calls)
    book = PositionBook()
    runner = SymbolRunner(SYMBOL, cfg(), store, dry_run=True, book=book, bootstrapped=True)
    h1_bars, m15_bars = make_bars()

    # бар j=2: з'являється кандидат -> tie-break -> черга підтвердження, далі Модуль 4+ НЕ викликається
    runner.on_new_m15_bar(h1_bars, m15_bars[:3])
    assert "classify" in calls
    tail = [c for c in calls if c != "classify"]
    assert tail == ["approach_bias", "tie_break", "winner"]
    assert not book.has(SYMBOL)

    # бар j=3: вікно підтвердження закрите -> Модулі 4 -> 5/6 -> 7 -> 8 -> 9 -> 9.5 -> 12 -> 10
    calls.clear()
    runner.on_new_m15_bar(h1_bars, m15_bars)
    assert calls == [
        "compute_adr", "confirm_signal",                 # Модуль 4 (перевірка вікна)
        "confirm_and_log",                               # Модуль 4 (фінальний запис)
        "compute_stop", "plan_entry",                    # SL -> TP/RR (Модулі 6/5)
        "atr", "local_extreme", "gas_tank", "log_stop",  # Модуль 6
        "lifecycle",                                     # Модуль 7
        "probability",                                   # Модуль 8
        "daily", "portfolio", "session",                 # Модулі 9, 9.5, 12
        "decision",                                      # Модуль 10
    ]
    # dry-run: _order.csv не створено, лічильники ризику не чіпали, позиція імітується книгою
    assert not list(tmp_path.glob("*_order.csv"))
    assert store.get_daily_risk(SYMBOL, "2026.03.02") == (0.0, 0)
    assert store.get_pending_order_acks(SYMBOL) == []
    assert book.has(SYMBOL)


def test_emergency_stop_blocks_pipeline(monkeypatch, store):
    store.insert_level(SYMBOL, 1.1000, "resistance", 5.0, 3, 0, False,
                       "2026.02.20T10:00", "2026.02.27T10:00")
    calls: list[str] = []
    _install_fakes(monkeypatch, calls)
    control = RuntimeControl()
    control.trigger_emergency_stop()
    runner = SymbolRunner(SYMBOL, cfg(), store, dry_run=True, control=control, bootstrapped=True)
    h1_bars, m15_bars = make_bars()
    runner.on_new_m15_bar(h1_bars, m15_bars[:3])
    assert calls == []


def test_pipeline_exception_does_not_kill_runner(monkeypatch, store):
    store.insert_level(SYMBOL, 1.1000, "resistance", 5.0, 3, 0, False,
                       "2026.02.20T10:00", "2026.02.27T10:00")

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(pattern_classifier, "classify_pattern", boom)
    runner = SymbolRunner(SYMBOL, cfg(), store, dry_run=True, bootstrapped=True)
    h1_bars, m15_bars = make_bars()
    runner.on_new_m15_bar(h1_bars, m15_bars[:3])      # не кидає виняток назовні
    runner.on_new_m15_bar(h1_bars, m15_bars)
    assert runner.consecutive_failures == 2


# --------------------------------------------------------------------
# Рестарт: лічильники й рівні відновлюються зі SQLite
# --------------------------------------------------------------------

def test_restart_restores_counters_levels_and_acks(tmp_path):
    db = tmp_path / "state" / "gerchik_state.db"
    s1 = StateStore(db)
    level_id = s1.insert_level(SYMBOL, 1.1000, "resistance", 5.0, 3, 0, False,
                               "2026.02.20T10:00", "2026.02.27T10:00")
    s1.add_daily_risk(SYMBOL, "2026.03.02", 0.0075)
    s1.record_trade_result(SYMBOL, "loss")
    s1.record_trade_result(SYMBOL, "loss")
    s1.set_rebound_stage(SYMBOL, level_id, "BPU1", "2026.03.02T09:15")
    s1.record_order_written(SYMBOL, "2026.03.02T09:30")
    s1.close()                                          # «процес вбито»

    s2 = StateStore(db)                                 # «новий процес» на тому ж db_path
    try:
        used, n = s2.get_daily_risk(SYMBOL, "2026.03.02")
        assert used == pytest.approx(0.0075) and n == 1
        assert s2.get_consecutive_losses(SYMBOL) == 2
        assert [r["price"] for r in s2.get_active_levels(SYMBOL)] == [1.1000]
        assert s2.get_rebound_stage(SYMBOL, level_id) == "BPU1"
        assert len(s2.get_pending_order_acks(SYMBOL)) == 1
    finally:
        s2.close()


def _write_order(tmp_path, bar_time="2026.03.02T09:30"):
    order = Order(symbol=SYMBOL, bar_time=bar_time, direction=-1, entry_price=1.1, stop_loss=1.101,
                  take_profit=1.097, ml_probability=0.6, tau=0.4, signal_type="rebound", rr=3.0)
    return broker.write_order_csv(order, tmp_path)


def test_recover_orphan_order_csv(store, tmp_path):
    _write_order(tmp_path)                              # csv є, ack-а немає (crash між write і ack)
    book = PositionBook()
    stats = recover_state([SYMBOL], cfg(), store, tmp_path, book)
    assert stats == {"orphans_recovered": 1, "positions_restored": 1}
    assert store.get_order_ack(SYMBOL, "2026.03.02T09:30")["status"] == "pending"
    assert store.get_daily_risk(SYMBOL, "2026.03.02")[1] == 1
    assert book.has(SYMBOL)

    # повторний старт ідемпотентний: другого ack/лічильника не з'являється
    stats2 = recover_state([SYMBOL], cfg(), store, tmp_path, PositionBook())
    assert stats2["orphans_recovered"] == 0
    assert store.get_daily_risk(SYMBOL, "2026.03.02")[1] == 1


def test_recover_ignores_stale_order_csv(store, tmp_path):
    path = _write_order(tmp_path)
    old = (datetime.now(timezone.utc) - timedelta(days=3)).timestamp()
    os.utime(path, (old, old))
    book = PositionBook()
    stats = recover_state([SYMBOL], cfg(), store, tmp_path, book)
    assert stats == {"orphans_recovered": 0, "positions_restored": 0}
    assert store.get_order_ack(SYMBOL, "2026.03.02T09:30") is None
    assert not book.has(SYMBOL)


# --------------------------------------------------------------------
# ReconcileWorker: закриття позиції -> реєстр + лічильник збитків
# --------------------------------------------------------------------

def test_reconcile_tracks_position_close_and_records_loss(store, tmp_path):
    store.record_order_written(SYMBOL, "2026.03.02T09:30")
    book = PositionBook()
    book.add(SYMBOL, -1, 0.0025, "2026.03.02T09:30")
    worker = ReconcileWorker([SYMBOL], cfg(), store, tmp_path, book, threading.Event())
    status_path = broker.status_json_path(tmp_path, SYMBOL)

    status_path.write_text(json.dumps({"position_open": True, "ticket": 123}), encoding="utf-8")
    worker.tick()
    assert store.get_pending_order_acks(SYMBOL) == []           # executed
    assert book.has(SYMBOL)

    status_path.write_text(json.dumps({"position_open": False, "last_trade_result": "loss"}), encoding="utf-8")
    worker.tick()
    assert not book.has(SYMBOL)
    assert store.get_consecutive_losses(SYMBOL) == 1


def test_reconcile_presumed_rejected_frees_book(store, tmp_path):
    store.record_order_written(SYMBOL, "2026.03.02T09:30")
    book = PositionBook()
    book.add(SYMBOL, -1, 0.0025, "2026.03.02T09:30")
    worker = ReconcileWorker([SYMBOL], cfg(), store, tmp_path, book, threading.Event())
    worker.tick(now=datetime.now(timezone.utc) + timedelta(minutes=30))   # таймаут звірки минув
    assert not book.has(SYMBOL)
    assert store.get_order_ack(SYMBOL, "2026.03.02T09:30")["status"] == "presumed_rejected_by_ea"


# --------------------------------------------------------------------
# Етап 5: облік dry-run угод для live gate (п. 16)
# --------------------------------------------------------------------

def _run_to_commit(monkeypatch, store, real_daily=None, **runner_kw):
    """Проганяє фейковий пайплайн до Модуля 10 (сигнал на барі j=2, рішення на j=3)."""
    store.insert_level(SYMBOL, 1.1000, "resistance", 5.0, 3, 0, False,
                       "2026.02.20T10:00", "2026.02.27T10:00")
    _install_fakes(monkeypatch, [])
    if real_daily is not None:                                        # справжній Модуль 9 замість фейка
        monkeypatch.setattr(runner_mod.trade_manager, "check_daily_limit_and_log", real_daily)
    book = PositionBook()
    runner = SymbolRunner(SYMBOL, cfg(), store, book=book, bootstrapped=True, **runner_kw)
    h1_bars, m15_bars = make_bars()
    runner.on_new_m15_bar(h1_bars, m15_bars[:3])
    runner.on_new_m15_bar(h1_bars, m15_bars)
    return runner, book, h1_bars, m15_bars


def test_dry_run_commit_is_recorded_for_the_gate_and_settled_by_simulator(monkeypatch, store):
    runner, book, h1_bars, m15_bars = _run_to_commit(monkeypatch, store, dry_run=True)

    assert store.get_dryrun_started_at(SYMBOL) is not None            # старт dry-run зафіксовано
    assert store.count_dryrun_trades(SYMBOL) == 1                    # угода пройшла весь пайплайн
    row = store.get_open_dryrun_trades(SYMBOL)[0]
    assert row["bar_time"] == "2026.03.02T09:30"                      # ключ = бар сигналу (як в order_acks)
    assert row["decided_bar_time"] == "2026.03.02T09:45"              # рішення ухвалено на останньому барі
    assert row["direction"] == -1 and row["risk_pct"] == 0.0025
    assert book.has(SYMBOL)

    # наступний бар пробиває TP short (1.0970): симулятор закриває угоду, книга звільняє символ
    tp_bar = bar("M15", datetime(2026, 3, 2, 10, 0), o=1.0990, h=1.0992, l=1.0965, c=1.0968)
    runner.on_new_m15_bar(h1_bars, m15_bars + [tp_bar])
    assert store.get_open_dryrun_trades(SYMBOL) == []
    closed = store.list_closed_dryrun_trades(SYMBOL)
    assert len(closed) == 1 and closed[0]["exit_reason"] == "take_profit" and closed[0]["pnl_r"] == 3.0
    assert not book.has(SYMBOL)
    # dry-run не чіпає live-лічильники (ті самі таблиці, що й у live)
    assert store.get_daily_risk(SYMBOL, "2026.03.02") == (0.0, 0)
    assert store.get_consecutive_losses(SYMBOL) == 0


def test_dashboard_forced_dry_run_symbol_is_tracked_too(monkeypatch, store, tmp_path):
    store.set_symbol_mode(SYMBOL, "dry_run")                          # процес live, але дашборд примусив dry-run
    _run_to_commit(monkeypatch, store, dry_run=False, mt5_files_dir=tmp_path)
    assert store.count_dryrun_trades(SYMBOL) == 1
    assert not list(tmp_path.glob("*_order.csv"))


def test_live_commit_does_not_touch_dryrun_gate_state(monkeypatch, store, tmp_path):
    store.set_symbol_mode(SYMBOL, "live")                             # явна дія оператора (дашборд, після gate)
    _run_to_commit(monkeypatch, store, dry_run=False, mt5_files_dir=tmp_path)
    assert list(tmp_path.glob("*_order.csv"))                         # справжній наказ записано
    assert store.count_dryrun_trades(SYMBOL) == 0
    assert store.get_dryrun_started_at(SYMBOL) is None                # live не запускає відлік днів dry-run


# --------------------------------------------------------------------
# Fail-closed live (§16): без явного дозволу runner не пише _order.csv
# --------------------------------------------------------------------

def test_no_symbol_mode_row_means_dry_run_not_live(monkeypatch, store, tmp_path):
    _run_to_commit(monkeypatch, store, dry_run=False, mt5_files_dir=tmp_path)   # без рядка symbol_mode
    assert not list(tmp_path.glob("*_order.csv"))                     # live-наказу немає
    assert store.count_dryrun_trades(SYMBOL) == 1                     # угода пішла в dry-run облік


def test_force_live_overrides_missing_mode_but_not_explicit_dry_run(monkeypatch, store, tmp_path):
    _run_to_commit(monkeypatch, store, dry_run=False, mt5_files_dir=tmp_path, force_live=True)
    assert list(tmp_path.glob("*_order.csv"))                         # свідомий обхід gate


def test_force_live_does_not_beat_dashboard_forced_dry_run(monkeypatch, store, tmp_path):
    store.set_symbol_mode(SYMBOL, "dry_run")
    _run_to_commit(monkeypatch, store, dry_run=False, mt5_files_dir=tmp_path, force_live=True)
    assert not list(tmp_path.glob("*_order.csv"))


def test_symbol_mode_read_error_is_fail_closed(store, tmp_path, monkeypatch):
    import sqlite3
    runner = SymbolRunner(SYMBOL, cfg(), store, mt5_files_dir=tmp_path, bootstrapped=True, force_live=True)

    def boom(_symbol):
        raise sqlite3.OperationalError("db locked")

    monkeypatch.setattr(store, "get_symbol_mode", boom)
    assert runner._effective_dry_run() is True                        # раніше повертало False (live)


def test_dry_run_respects_daily_trade_limit(monkeypatch, store):
    """Раніше dry-run ігнорував trades_per_day (лічильники були спільні з live й не оновлювались)."""
    from decision import trade_manager
    n = cfg().get("money_management", "trades_per_day")
    for i in range(n):
        store.record_dryrun_trade(SYMBOL, f"2026.03.02T0{i}:00", f"2026.03.02T0{i}:00", -1, "rebound",
                                  1.1, 1.101, 1.097, 3.0, 0.0001, 0.5, 0.5)
    seen = {}
    real = trade_manager.check_daily_limit_and_log

    def spy(*a, **kw):
        res = real(*a, **kw)
        seen["res"] = res
        return res

    _run_to_commit(monkeypatch, store, real_daily=spy, dry_run=True)
    assert seen["res"].allowed is False and seen["res"].reason == "daily_trade_count_reached"
    # (рішення Модуля 10 тут фейкове й завжди accepted — реальне відхилення покрите test_decision_engine)


def _executed_ack(store, bar_time="2026.03.02T09:30", rr=3.1):
    store.record_order_written(SYMBOL, bar_time, rr=rr)
    store.resolve_order_ack(SYMBOL, bar_time, "executed", 555)


def _close_via_status(store, tmp_path, status_after):
    book = PositionBook()
    book.add(SYMBOL, -1, 0.0025, "2026.03.02T09:30")
    worker = ReconcileWorker([SYMBOL], cfg(), store, tmp_path, book, threading.Event())
    p = broker.status_json_path(tmp_path, SYMBOL)
    p.write_text(json.dumps({"position_open": True, "ticket": 555}), encoding="utf-8")
    worker.tick()
    p.write_text(json.dumps({"position_open": False, **status_after}), encoding="utf-8")
    worker.tick()


def test_live_close_records_estimated_r_for_win_and_loss(store, tmp_path):
    _executed_ack(store)
    _close_via_status(store, tmp_path, {"last_trade_result": "win", "updated_at": "2026.03.02 12:00:00"})
    row = store.get_order_ack(SYMBOL, "2026.03.02T09:30")
    assert (row["result"], row["pnl_r"], row["pnl_source"]) == ("win", 3.1, "estimated_from_rr")
    _executed_ack(store, "2026.03.03T09:30", rr=3.0)
    _close_via_status(store, tmp_path, {"last_trade_result": "loss", "updated_at": "2026.03.03 12:00:00"})
    assert store.get_order_ack(SYMBOL, "2026.03.03T09:30")["pnl_r"] == -1.0
    assert store.get_loss_streak(SYMBOL) == (1, "2026.03.03")


def test_live_close_prefers_ea_reported_r(store, tmp_path):
    _executed_ack(store)
    _close_via_status(store, tmp_path, {"last_trade_result": "win", "last_close_r": 2.4})
    row = store.get_order_ack(SYMBOL, "2026.03.02T09:30")
    assert (row["pnl_r"], row["pnl_source"]) == (2.4, "ea_r")
