"""
Етап 1 (ТЗ-продовження): наскрізне логування (§6 основного ТЗ).

Правило "немає мовчазних дір" (§6.1): для кожного модуля кількість записів у
pipeline_*.jsonl дорівнює кількості викликів модуля — незалежно від
результату (passed / rejected / skipped).
"""
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backtest.engine import run_backtest
from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from decision import entry_planner, portfolio_risk, stop_engine, trade_lifecycle, trade_manager
from execution import broker
from decision.decision_engine import Order, evaluate_signal_and_log
from filters.session_filter import is_session_blocked_and_log
from levels import level_engine
from scoring.probability import compute_probability_and_log
from signals.pattern_classifier import ActiveLevel, PatternCandidate, classify_with_tie_break, log_no_pattern
from state.store import StateStore
from utils.pipeline_log import PipelineLogger
from utils.slippage_report import build_slippage_report, write_slippage_report
from utils.summary_report import build_summary, load_records, write_summary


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


@pytest.fixture()
def logs_dir(tmp_path):
    return tmp_path / "logs"


@pytest.fixture()
def logger(logs_dir, config):
    return PipelineLogger(logs_dir, config.version)


def read_all(logs_dir: Path) -> list[dict]:
    out = []
    for f in sorted(Path(logs_dir).glob("pipeline_*.jsonl")):
        out += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def by_module(records, module):
    return [r for r in records if r["module"] == module]


def check(record, name):
    return next(c for c in record["checks"] if c["name"] == name)


def lvl(id_, price, level_type, strength=5.0) -> ActiveLevel:
    return ActiveLevel(id=id_, price=price, level_type=level_type, strength=strength)


def bar(symbol, tf, dt, o, h, l, c) -> Bar:
    return Bar(symbol=symbol, timeframe=tf, bar_time_raw=dt.strftime("%Y.%m.%dT%H:%M"), bar_time_dt=dt,
               open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


# ------------------------------------------------------------------ Модуль 5

def test_module5_one_record_per_call_regardless_of_result(config, logger, logs_dir):
    levels = [lvl(1, 1.1100, "resistance"), lvl(2, 1.1500, "resistance")]
    # (a) немає протилежного рівня в напрямку угоди
    entry_planner.plan_entry_and_log(1.1000, "support", 1, [], 0.0010, config, "EURUSD", "t1", logger)
    # (b) жоден рівень не дає RR>=3 (до 1.1100: RR=1)
    entry_planner.plan_entry_and_log(1.1000, "support", 1, [lvl(1, 1.1010, "resistance")], 0.0010, config, "EURUSD", "t2", logger)
    # (c) перший рівень не годиться, другий дає RR=5 -> 2 ітерації
    plan = entry_planner.plan_entry_and_log(1.1000, "support", 1, levels[:1] + [lvl(3, 1.1050, "resistance")],
                                            0.0010, config, "EURUSD", "t3", logger)
    assert plan.accepted is True

    recs = by_module(read_all(logs_dir), 5)
    assert len(recs) == 3
    assert check(recs[0], "tp_level_found")["passed"] is False and recs[0]["result"] == "rejected"
    assert recs[1]["reason"] == "no_level_satisfies_rr_min"
    assert check(recs[1], "rr_at_first_candidate")["value"] == pytest.approx(1.0)
    assert recs[2]["result"] == "passed"
    assert check(recs[2], "tp_iteration_count")["value"] == 1
    assert {c["name"] for c in recs[2]["checks"]} == {"tp_level_found", "rr_at_first_candidate", "tp_iteration_count"}


def test_module5_second_level_iteration_counted(config, logger, logs_dir):
    levels = [lvl(1, 1.1010, "resistance"), lvl(2, 1.1050, "resistance")]
    plan = entry_planner.plan_entry_and_log(1.1000, "support", 1, levels, 0.0010, config, "EURUSD", "t", logger)
    assert plan.levels_tried == 2
    rec = by_module(read_all(logs_dir), 5)[0]
    assert check(rec, "tp_iteration_count")["value"] == 2
    assert check(rec, "rr_at_first_candidate")["passed"] is False   # ближній рівень RR=1 < 3


# ------------------------------------------------------------------ Модуль 6

def _stop(config, entry=1.1000):
    return stop_engine.compute_stop(entry, entry, 1, config, "EURUSD")


def test_module6_rr_below_min_is_visible_in_log(config, logger, logs_dir):
    """§11.7.4: рядок з passed:false при RR<3 має бути видно без відкриття коду."""
    stop = _stop(config)
    tp = 1.1000 + 2 * stop.delta_sl        # RR = 2
    rr, ok = stop_engine.log_stop_evaluation(logger, "EURUSD", "t", 1.1000, stop, tp, 0.01, 0.5, True, False, config)
    assert ok is False and rr == pytest.approx(2.0)
    rec = by_module(read_all(logs_dir), 6)[0]
    assert rec["result"] == "rejected" and rec["reason"] == "rr_below_min"
    assert check(rec, "rr_min_check")["passed"] is False
    assert check(rec, "rr_min_check")["value"] == pytest.approx(2.0)
    assert {c["name"] for c in rec["checks"]} == {
        "sl_calc", "sl_tech", "sl_tech_within_1_2x_calc", "rr", "rr_min_check", "atr_daily_min_ratio", "gas_tank_ok",
    }


def test_module6_one_record_per_call_all_outcomes(config, logger, logs_dir):
    stop = _stop(config)
    good_tp = 1.1000 + 4 * stop.delta_sl
    stop_engine.log_stop_evaluation(logger, "EURUSD", "a", 1.1000, stop, good_tp, 0.05, 0.9, True, False, config)   # passed
    stop_engine.log_stop_evaluation(logger, "EURUSD", "b", 1.1000, stop, None, 0.05, 0.9, True, False, config)      # немає TP
    stop_engine.log_stop_evaluation(logger, "EURUSD", "c", 1.1000, stop, good_tp, 0.00001, 0.9, True, False, config)  # ATR замалий
    stop_engine.log_stop_evaluation(logger, "EURUSD", "d", 1.1000, stop, good_tp, 0.05, 0.05, False, True, config)   # gas tank breakout
    stop_engine.log_stop_evaluation(logger, "EURUSD", "e", 1.1000, stop, good_tp, 0.05, 0.05, False, False, config)  # gas tank не стосується
    recs = by_module(read_all(logs_dir), 6)
    assert [r["result"] for r in recs] == ["passed", "rejected", "rejected", "rejected", "passed"]
    assert [r["reason"] for r in recs] == [None, "no_take_profit_level", "atr_daily_below_min_ratio",
                                           "gas_tank_exhausted", None]


def test_module6_without_logger_writes_nothing_and_returns_rr(config, logs_dir):
    stop = _stop(config)
    rr, ok = stop_engine.log_stop_evaluation(None, "EURUSD", "t", 1.1000, stop, 1.1000 + 4 * stop.delta_sl,
                                             0.05, 0.9, True, False, config)
    assert ok and rr == pytest.approx(4.0)
    assert read_all(logs_dir) == []


# ------------------------------------------------------------------ Модуль 7

def test_module7_logs_deadline_and_bars_remaining(config, logger, logs_dir):
    d = trade_lifecycle.compute_deadline_and_log("2026.09.17T17:00", config, "EURUSD", logger)
    trade_lifecycle.compute_deadline_and_log("2026.09.17T17:00", config, "EURUSD", logger,
                                             current_bar_time="2026.09.17T23:00")  # прострочено
    recs = by_module(read_all(logs_dir), 7)
    assert len(recs) == 2
    assert check(recs[0], "deadline_bar_time")["value"] == d.deadline_bar_time
    assert check(recs[0], "bars_remaining")["value"] == d.max_bars and recs[0]["result"] == "passed"
    assert recs[1]["result"] == "rejected" and check(recs[1], "bars_remaining")["passed"] is False


# ------------------------------------------------------------------ Модуль 8

def test_module8_logs_components_probability_and_tau(config, logger, logs_dir):
    prob = compute_probability_and_log(4.0, 2.5, "rebound_likely", "rebound", 5.0, config, "EURUSD", "t", logger)
    compute_probability_and_log(0.0, 0.0, "neutral", "breakout", 3.0, config, "EURUSD", "t2", logger)
    recs = by_module(read_all(logs_dir), 8)
    assert len(recs) == 2
    assert check(recs[0], "ml_probability")["value"] == pytest.approx(prob.ml_probability)
    assert check(recs[0], "tau")["value"] == pytest.approx(prob.tau)
    for name in ("level_strength_component", "impulse_component", "approach_bias_component", "rr_bonus_component"):
        assert check(recs[0], name)["value"] is not None


# ------------------------------------------------------------------ Модуль 9

def test_module9_one_record_per_call_and_reasons(config, store, logger, logs_dir):
    bt = "2026.09.17T17:15"
    trade_manager.check_daily_limit_and_log(store, "EURUSD", bt, config, logger)          # ok
    for _ in range(3):
        store.record_trade_result("EURUSD", "loss")
    trade_manager.check_daily_limit_and_log(store, "EURUSD", bt, config, logger)          # 3 збитки поспіль
    recs = by_module(read_all(logs_dir), 9)
    assert len(recs) == 2
    assert recs[0]["result"] == "passed"
    assert recs[1]["result"] == "rejected" and recs[1]["reason"] == "max_consecutive_losses_reached"
    assert check(recs[1], "consecutive_losses")["value"] == 3 and check(recs[1], "consecutive_losses")["passed"] is False
    assert check(recs[1], "max_consecutive_losses")["value"] == 3
    assert {"daily_risk_used_pct", "daily_risk_limit_pct"} <= {c["name"] for c in recs[0]["checks"]}


# ------------------------------------------------------------------ Модуль 9.5

def test_module95_group_and_non_group_and_exceeded(config, logger, logs_dir):
    bt = "t"
    portfolio_risk.check_portfolio_limit_and_log([], "EURUSD", 1, 0.005, config, bt, logger)             # у групі, ok
    portfolio_risk.check_portfolio_limit_and_log([], "GBPJPY", 1, 0.005, config, bt, logger)             # jpy_group
    open_pos = [portfolio_risk.OpenPosition("XAUUSD", 1, 0.03)]
    res = portfolio_risk.check_portfolio_limit_and_log(open_pos, "EURUSD", 1, 0.01, config, bt, logger)  # перевищено
    assert res.allowed is False
    recs = by_module(read_all(logs_dir), 9.5)
    assert len(recs) == 3
    assert check(recs[0], "correlation_group")["value"] == "usd_group"
    assert recs[2]["result"] == "rejected" and check(recs[2], "group_risk_pct")["passed"] is False
    assert check(recs[2], "max_group_risk_pct")["value"] == 0.035


def test_module95_symbol_outside_groups_still_logged(config, logger, logs_dir):
    # символ без групи — через явний виклик з символом, якого немає в конфізі груп
    res = portfolio_risk.check_portfolio_limit_and_log([], "NZDCAD", 1, 0.005, config, "t", logger)
    assert res.allowed and res.group_name is None
    rec = by_module(read_all(logs_dir), 9.5)[0]
    assert rec["result"] == "passed" and rec["reason"] == "not_in_correlation_group"


# ------------------------------------------------------------------ Модуль 10 (decision_engine)

def _decision_kwargs(config, **over):
    kw = dict(symbol="EURUSD", bar_time="2026.09.17T17:15", direction=1, entry_price=1.15, stop_loss=1.148,
              take_profit=1.16, rr=5.0, signal_type="rebound", ml_probability=0.7, tau=0.2, confirmed=True,
              gas_tank_ok=True, daily_limit_ok=True, portfolio_limit_ok=True, session_blocked=False, config=config)
    kw.update(over)
    return kw


def test_module10_decision_logs_all_six_gates_every_call(config, logger, logs_dir):
    evaluate_signal_and_log(logger, "M15", **_decision_kwargs(config))
    evaluate_signal_and_log(logger, "M15", **_decision_kwargs(config, rr=1.0))
    evaluate_signal_and_log(logger, "M15", **_decision_kwargs(config, session_blocked=True))
    recs = [r for r in read_all(logs_dir) if r["module_name"] == "decision_engine"]
    assert len(recs) == 3
    for r in recs:
        assert [c["name"] for c in r["checks"]] == ["rr", "confirmed", "gas_tank", "daily_limit",
                                                    "portfolio_limit", "session"]
    assert recs[0]["result"] == "passed" and recs[0]["entry_price"] == 1.15 and recs[0]["ml_probability"] == 0.7
    assert recs[1]["reason"] == "rr_failed" and check(recs[1], "rr")["passed"] is False
    assert recs[2]["reason"] == "session_failed"


# ------------------------------------------------------------------ Модуль 10 (broker)

def _order(bar_time="2026.09.17T17:15"):
    return Order("EURUSD", bar_time, 1, 1.15, 1.148, 1.16, 0.7, 0.2, "rebound", 5.0)


def test_broker_submit_and_reconcile_events_are_logged(config, store, logger, logs_dir, tmp_path):
    files = tmp_path / "mt5"
    files.mkdir()
    broker.submit_order(_order("2026.09.17T17:15"), files, store, logger)
    broker.submit_order(_order("2026.09.17T18:15"), files, store, logger)

    # 1-й ордер: EA підтвердив; 2-й: ще pending (подія не пишеться)
    (files / "EURUSD_status.json").write_text(json.dumps(
        {"symbol": "EURUSD", "position_open": True, "ticket": 42, "open_price": 1.15012}), encoding="utf-8")
    now = datetime.now(timezone.utc)
    events = broker.reconcile_pending_acks(store, config, files, now=now, logger=logger)
    assert {e["status"] for e in events} == {"executed"} and len(events) == 2  # обидва бачать position_open

    recs = [r for r in read_all(logs_dir) if r["module_name"] == "broker"]
    submits = [r for r in recs if r["event"] == "submit_order"]
    acks = [r for r in recs if r["event"] == "order_ack"]
    assert len(submits) == 2 and all(r["result"] == "passed" for r in submits)
    assert len(acks) == 2 and all(r["ack_status"] == "executed" and r["fill_price"] == 1.15012 for r in acks)


def test_broker_pending_writes_no_record_and_timeout_writes_rejected(config, store, logger, logs_dir, tmp_path):
    files = tmp_path / "mt5"
    files.mkdir()
    broker.submit_order(_order(), files, store, logger)
    now = datetime.now(timezone.utc)
    assert broker.reconcile_pending_acks(store, config, files, now=now, logger=logger) == []   # ще pending
    assert [r for r in read_all(logs_dir) if r.get("event") == "order_ack"] == []

    later = now + timedelta(minutes=config.get("execution", "order_ack_timeout_min") + 1)
    events = broker.reconcile_pending_acks(store, config, files, now=later, logger=logger)
    assert events[0]["status"] == "presumed_rejected_by_ea"
    ack = [r for r in read_all(logs_dir) if r.get("event") == "order_ack"]
    assert len(ack) == 1 and ack[0]["result"] == "rejected" and ack[0]["reason"] == "no ack within timeout"


def test_broker_submit_failure_is_logged_and_reraised(config, store, logger, logs_dir, tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(OSError):
        broker.submit_order(_order(), missing_dir, store, logger)
    rec = [r for r in read_all(logs_dir) if r["module_name"] == "broker"][0]
    assert rec["result"] == "rejected" and rec["reason"].startswith("submit_failed")
    assert store.get_pending_order_acks() == []   # pending без файлу не з'являється


# ------------------------------------------------------------------ Модуль 12

def test_module12_skipped_when_blocked_passed_otherwise(config, logger, logs_dir):
    assert is_session_blocked_and_log("GBPJPY", "2026.09.17T22:00", config, logger) is True
    assert is_session_blocked_and_log("GBPJPY", "2026.09.17T12:00", config, logger) is False
    assert is_session_blocked_and_log("EURUSD", "2026.09.17T22:00", config, logger) is False
    recs = by_module(read_all(logs_dir), 12)
    assert [r["result"] for r in recs] == ["skipped", "passed", "passed"]
    assert "21:00-01:00" in recs[0]["reason"]


# ------------------------------------------------------------------ Модулі 2 і 3

def test_module2_single_record_per_h1_bar_even_when_two_levels_touched(config, store, logger, logs_dir):
    eps = config.symbol("EURUSD").price_delta(config.get("levels", "eps_points"))
    for price, t in ((1.1000, "support"), (1.1000 + eps * 0.5, "support")):
        store.insert_level("EURUSD", price=price, level_type=t, strength=3.0, touches=3, false_breakouts=0,
                           is_paranormal=False, first_touch_time="2026.09.01T00:00",
                           last_touch_time="2026.09.02T00:00")
    dt = datetime(2026, 9, 17, 10, 0)
    history = [bar("EURUSD", "H1", dt - timedelta(hours=1), 1.1010, 1.1020, 1.1005, 1.1015),
               bar("EURUSD", "H1", dt, 1.1010, 1.1020, 1.1000, 1.1015)]   # low = 1.1000 зачіпає обидва
    level_engine.update_on_new_h1_bar(history, "EURUSD", config, store, logger)
    # і бар, що не зачіпає жодного рівня
    history.append(bar("EURUSD", "H1", dt + timedelta(hours=1), 1.1100, 1.1120, 1.1090, 1.1110))
    level_engine.update_on_new_h1_bar(history, "EURUSD", config, store, logger)

    recs = by_module(read_all(logs_dir), 2)
    assert len(recs) == 2
    assert recs[0]["result"] == "passed" and len(recs[0]["level_ids"]) == 2
    assert recs[1]["result"] == "skipped"


def test_module3_records_winner_ambiguity_and_no_pattern(config, logger, logs_dir):
    def cand(level_id, price, bar_time, sig="rebound"):
        return PatternCandidate(level_id=level_id, level_price=price, level_type="support", signal_type=sig,
                                direction=1, touch_index=0, signal_index=1, bar_time=bar_time)
    per_level = [
        cand(1, 1.10, "t1"),                                   # єдиний кандидат -> переможець
        cand(2, 1.10, "t2"), cand(3, 1.11, "t2"),              # однакові σ і тип -> неоднозначність
    ]
    winners = classify_with_tie_break(per_level, {1: 5.0, 2: 5.0, 3: 5.0}, logger, "EURUSD")
    log_no_pattern(logger, "EURUSD", "M15", "t3", n_levels_checked=7)
    assert len(winners) == 1
    recs = by_module(read_all(logs_dir), 3)
    assert [r["result"] for r in recs] == ["passed", "rejected", "skipped"]
    assert recs[1]["reason"] == "ambiguous_candidates_same_bar"
    assert recs[2]["reason"] == "no_pattern_candidate_on_bar"


# ------------------------------------------------------------------ DoD: один сигнал -> рівно 11 записів

def _background_h1_history(days=20):
    start = datetime(2026, 1, 1)
    out = []
    for d in range(days):
        dt = start + timedelta(days=d)
        o = 1.1500 + d * 0.0003
        out.append(bar("EURUSD", "H1", dt, o, o + 0.0010, o - 0.0010, o + 0.0002))
    return out


def _insert_level(store, price, level_type, strength=5.0):
    return store.insert_level("EURUSD", price=price, level_type=level_type, strength=strength, touches=4,
                              false_breakouts=0, is_paranormal=False, first_touch_time="2026.01.01T00:00",
                              last_touch_time="2026.01.05T00:00")


def test_dod_one_signal_through_whole_pipeline_gives_eleven_records(config, store, logger, logs_dir):
    """Модуль 2 (H1-бар) + Модулі 3..12 на одному M15-сигналі = рівно 11 записів,
    по одному на кожен з модулів 2,3,4,5,6,7,8,9,9.5,10,12 — жодного мовчазного кроку.
    (Записи broker — окремі події ПІСЛЯ рішення, тут бектест-виконавець, тож їх немає.)"""
    h1_bars = _background_h1_history()
    _insert_level(store, 1.10000, "support")
    _insert_level(store, 1.10500, "resistance")

    # Модуль 2: один H1-бар, що зачіпає support (1.10000)
    h1_touch = bar("EURUSD", "H1", h1_bars[-1].bar_time_dt + timedelta(hours=1), 1.1004, 1.1010, 1.10000, 1.1006)
    level_engine.update_on_new_h1_bar(h1_bars + [h1_touch], "EURUSD", config, store, logger)

    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [
        bar("EURUSD", "M15", m15_day, 1.10005, 1.10015, 1.10000, 1.10010),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=15), 1.10010, 1.10210, 1.10005, 1.10200),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=30), 1.10200, 1.10300, 1.10190, 1.10290),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=45), 1.10290, 1.10300, 1.10250, 1.10270),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=60), 1.10270, 1.10280, 1.10240, 1.10250),
        # Етап 6: вхід виконується лише після вікна підтвердження і повернення ціни до L
        bar("EURUSD", "M15", m15_day + timedelta(minutes=75), 1.10250, 1.10260, 1.10000, 1.10040),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=90), 1.10040, 1.10660, 1.10030, 1.10650),
    ]
    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store, logger)
    assert len(result.trades) == 1

    recs = read_all(logs_dir)
    assert len(recs) == 11
    assert sorted(r["module"] for r in recs) == [2, 3, 4, 5, 6, 7, 8, 9, 9.5, 10, 12]
    assert all(r["config_version"] == config.version for r in recs)
    signal_chain = [r for r in recs if r["module"] != 2]
    assert len({(r["symbol"], r["bar_time"]) for r in signal_chain}) == 1     # ключ bar_time+symbol (п. 6.2)
    assert all(r["result"] == "passed" for r in recs)
    assert [r for r in recs if r["module"] == 10][0]["accepted"] is True


def test_rejected_signal_still_yields_record_for_every_downstream_module(config, store, logger, logs_dir):
    """Немає протилежного рівня для TP -> Модуль 5 відхиляє; 7/9/9.5/12/10 пишуть skipped,
    Модуль 6 і 8 (рахуються завжди) — свої записи. Ланцюжок 3..12 без пропусків
    (порядок бару в пайплайні: ключ bar_time+symbol, п. 6.2)."""
    h1_bars = _background_h1_history()
    _insert_level(store, 1.10000, "support")            # resistance для TP немає
    m15_day = h1_bars[-1].bar_time_dt + timedelta(hours=1)
    m15_bars = [
        bar("EURUSD", "M15", m15_day, 1.10005, 1.10015, 1.10000, 1.10010),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=15), 1.10010, 1.10210, 1.10005, 1.10200),
        bar("EURUSD", "M15", m15_day + timedelta(minutes=30), 1.10200, 1.10660, 1.10190, 1.10650),
    ]
    result = run_backtest("EURUSD", h1_bars, m15_bars, config, store, logger)
    assert result.trades == []
    records = read_all(logs_dir)
    chains: dict[str, list[dict]] = {}
    for r in records:
        chains.setdefault(r["bar_time"], []).append(r)

    # кожен сигнал, що дійшов до Модуля 3, лишив по запису у кожному з модулів 3..12 — без дір
    for bt, chain in chains.items():
        assert sorted(r["module"] for r in chain) == [3, 4, 5, 6, 7, 8, 9, 9.5, 10, 12], bt

    first = chains[min(chains)]
    m5 = by_module(first, 5)[0]
    assert m5["result"] == "rejected" and m5["reason"] == "no_opposite_level_in_trade_direction"
    for m in (7, 9, 9.5, 10, 12):
        rec = by_module(first, m)[0]
        assert rec["result"] == "skipped" and rec["reason"].startswith("upstream_rejected")


# ------------------------------------------------------------------ summary_report

def test_summary_empty_day_does_not_crash(logs_dir):
    path = write_summary(logs_dir, "2099-01-01")
    text = path.read_text(encoding="utf-8")
    assert path.name == "summary_2099-01-01.md"
    assert "0 барів, 0 угод" in text and "Прийнятих наказів немає" in text


def test_summary_counts_top3_reasons_and_orders(config, logger, logs_dir):
    stop = _stop(config)
    good_tp = 1.1000 + 4 * stop.delta_sl
    for i in range(3):   # 3 × rr_below_min
        stop_engine.log_stop_evaluation(logger, "EURUSD", f"r{i}", 1.1, stop, 1.1 + 2 * stop.delta_sl, 0.05, 0.9, True, False, config)
    for i in range(2):   # 2 × atr
        stop_engine.log_stop_evaluation(logger, "EURUSD", f"a{i}", 1.1, stop, good_tp, 0.00001, 0.9, True, False, config)
    stop_engine.log_stop_evaluation(logger, "EURUSD", "g", 1.1, stop, good_tp, 0.05, 0.05, False, True, config)
    stop_engine.log_stop_evaluation(logger, "EURUSD", "none", 1.1, stop, None, 0.05, 0.9, True, False, config)
    stop_engine.log_stop_evaluation(logger, "EURUSD", "ok", 1.1, stop, good_tp, 0.05, 0.9, True, False, config)
    evaluate_signal_and_log(logger, "M15", **_decision_kwargs(config))

    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    text = build_summary(load_records(logs_dir, date), date)
    row6 = next(line for line in text.splitlines() if line.startswith("| 6 |"))
    cells = [c.strip() for c in row6.split("|")]
    assert cells[3] == "8" and cells[4] == "1"       # записів / passed
    reasons = cells[7]
    assert reasons.startswith("rr_below_min ×3; atr_daily_below_min_ratio ×2;")
    assert reasons.count("×") == 3                    # рівно топ-3
    assert "## Прийняті накази" in text
    assert "rebound" in text and "5.00" in text and "0.700" in text


def test_summary_tolerates_truncated_line(logs_dir, logger, config):
    logger.skip("EURUSD", "M15", "t", 12, "x")
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with open(logs_dir / f"pipeline_{date}.jsonl", "a", encoding="utf-8") as f:
        f.write('{"broken": ')
    assert len(load_records(logs_dir, date)) == 1


# ------------------------------------------------------------------ slippage_report

def test_slippage_empty_day_does_not_crash(logs_dir, config):
    path = write_slippage_report(logs_dir, "2099-01-01", config)
    assert path.name == "slippage_2099-01-01.md"
    assert "0 угод" in path.read_text(encoding="utf-8")


def test_slippage_report_numbers(config, logger, logs_dir):
    """Пряма перевірка арифметики звіту на синтетичних записах broker (без EA/файлів)."""
    point = config.symbol("EURUSD").point_size
    recs = []
    def submit(bt, direction=1):
        return {"symbol": "EURUSD", "bar_time": bt, "module": 10, "module_name": "broker", "event": "submit_order",
                "result": "passed", "entry_price": 1.15, "direction": direction}
    def ack(bt, status, fill=None):
        r = {"symbol": "EURUSD", "bar_time": bt, "module": 10, "module_name": "broker", "event": "order_ack",
             "ack_status": status, "result": "passed" if status == "executed" else "rejected"}
        if fill is not None:
            r["fill_price"] = fill
        return r
    recs += [submit("b1"), ack("b1", "executed", fill=1.15 + 20 * point)]       # long, +20 пунктів = гірше
    recs += [submit("b2", direction=-1), ack("b2", "executed", fill=1.15 + 10 * point)]  # short, вище = краще (-10)
    recs += [submit("b3"), ack("b3", "presumed_rejected_by_ea")]                  # великий рух -> впирання
    recs += [submit("b4")]                                                        # ще pending
    dt = datetime(2026, 9, 17, 17, 0)
    bars = [bar("EURUSD", "M15", dt, 1.15, 1.16, 1.14, 1.15),
            Bar("EURUSD", "M15", "b3", dt, 1.15, 1.16, 1.14, 1.15 + 200 * point, 1, 1, 0)]
    text = build_slippage_report(recs, "2026-09-17", config, {"EURUSD": bars})
    row = next(line for line in text.splitlines() if line.startswith("| EURUSD | 4 |"))
    cells = [c.strip() for c in row.split("|")]
    assert cells[3:6] == ["2", "1", "1"]           # executed / rejected / pending
    assert cells[6] == "5.0 / 20.0"                # сер.(20, -10)=5.0; макс=20
    assert cells[7] == "1/1 / 1"                   # проксі-дрейф (200п ≥ 150): всього 1 з 1 виміряних, серед rejected 1
