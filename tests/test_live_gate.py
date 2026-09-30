"""Етап 5 — тести decision/live_gate.py (§16).

DoD:
  * символ зі свіжим стартом dry-run (0 днів, 0 угод) -> усі критерії False, перемикач заблоковано;
  * символ з достатньою історією dry-run і низькою просадкою -> усі критерії True.
Плюс: межі порогів, математика просадки, симуляція закриття dry-run угод (без lookahead),
ідемпотентність, валідація конфіга й інтеграція з дашбордом (dashboard/data_access.load_gate_view).
"""
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from dashboard import data_access as da
from data.loader import Bar
from decision import live_gate
from decision.live_gate import CRIT_DAYS, CRIT_DRAWDOWN, CRIT_TRADES, check_gate_criteria, max_drawdown
from execution.decision_engine import Order
from state.store import StateStore

SYMBOL = "EURUSD"
NOW = datetime(2026, 9, 29, 12, 0, tzinfo=timezone.utc)
T0 = datetime(2026, 5, 1, 0, 0)


def cfg() -> AppConfig:
    return AppConfig.load(DEFAULT_CONFIG_PATH)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state" / "gate.db")
    yield s
    s.close()


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y.%m.%dT%H:%M")


def bar(dt: datetime, o=1.1000, h=1.1005, l=1.0995, c=1.1000) -> Bar:
    return Bar(symbol=SYMBOL, timeframe="M15", bar_time_raw=fmt(dt), bar_time_dt=dt,
               open=o, high=h, low=l, close=c, tick_volume=100, spread=1, real_volume=0)


def order(bar_time: str, direction=-1, entry=1.1000, sl=1.1010, tp=1.0970, rr=3.0) -> Order:
    return Order(symbol=SYMBOL, bar_time=bar_time, direction=direction, entry_price=entry, stop_loss=sl,
                 take_profit=tp, ml_probability=0.6, tau=0.4, signal_type="rebound", rr=rr)


def seed_trades(store, n_closed, pnl_r, risk=0.005, n_open=0, start=0):
    """n_closed закритих угод з однаковим pnl_r + n_open відкритих. Час — унікальний і зростаючий."""
    for i in range(start, start + n_closed + n_open):
        bt = fmt(T0 + timedelta(minutes=15 * i))
        store.record_dryrun_trade(SYMBOL, bt, bt, -1, "rebound", 1.1, 1.101, 1.097, 3.0, risk, 0.6, 0.4)
        if i < start + n_closed:
            store.close_dryrun_trade(SYMBOL, bt, fmt(T0 + timedelta(minutes=15 * i + 15)), 1.1,
                                     "take_profit" if pnl_r > 0 else "stop_loss", pnl_r)


def started_ago(store, days=0, extra=timedelta(0)):
    store.mark_dryrun_started(SYMBOL, (NOW - timedelta(days=days) - extra).isoformat())


# ---------------------------------------------------------------------------
# DoD
# ---------------------------------------------------------------------------

def test_fresh_dryrun_start_all_criteria_false(store):
    store.mark_dryrun_started(SYMBOL, NOW.isoformat())               # старт щойно: 0 днів, 0 угод
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert {n: c.passed for n, c in st.criteria.items()} == {CRIT_DAYS: False, CRIT_TRADES: False, CRIT_DRAWDOWN: False}
    assert not st.all_passed and not st.live_switch_enabled
    assert len(st.blockers) == 3


def test_never_started_all_criteria_false(store):
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert st.dryrun_started_at is None
    assert not any(c.passed for c in st.criteria.values())
    assert "не запускався" in st.criteria[CRIT_DAYS].detail


def test_enough_history_low_drawdown_all_true(store):
    started_ago(store, days=31)
    seed_trades(store, 8, +3.0)
    seed_trades(store, 14, -1.0, start=8)          # 22 закриті угоди, сумарно -6R*0.5% ~ -3% просадки
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert all(c.passed for c in st.criteria.values()), st.criteria
    assert st.all_passed and st.live_switch_enabled and st.blockers == []
    assert st.closed_trades == 22 and st.total_r == pytest.approx(8 * 3 - 14)


# ---------------------------------------------------------------------------
# Межі порогів
# ---------------------------------------------------------------------------

def test_days_boundary_uses_full_elapsed_days(store):
    seed_trades(store, 20, +1.0)
    store.mark_dryrun_started(SYMBOL, (NOW - timedelta(days=30)).isoformat())
    assert check_gate_criteria(SYMBOL, cfg(), store, now=NOW).criteria[CRIT_DAYS].passed          # рівно 30 діб

    store2 = store
    with store2.transaction() as conn:
        conn.execute("UPDATE symbol_dryrun_state SET started_at=? WHERE symbol=?",
                     ((NOW - timedelta(days=30) + timedelta(minutes=1)).isoformat(), SYMBOL))
    c = check_gate_criteria(SYMBOL, cfg(), store, now=NOW).criteria[CRIT_DAYS]
    assert not c.passed and c.actual == 29.0                                                       # на хвилину бракує


def test_trades_boundary_counts_open_and_closed(store):
    started_ago(store, days=40)
    seed_trades(store, 18, +1.0, n_open=1)                                                         # 19 всього
    assert not check_gate_criteria(SYMBOL, cfg(), store, now=NOW).criteria[CRIT_TRADES].passed
    seed_trades(store, 0, 0.0, n_open=1, start=19)                                                 # 20-та (відкрита)
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert st.criteria[CRIT_TRADES].passed and st.criteria[CRIT_TRADES].actual == 20.0
    assert st.criteria[CRIT_DRAWDOWN].passed                                                        # 18 закритих у плюс


def test_drawdown_over_limit_blocks_only_that_criterion(store):
    started_ago(store, days=40)
    seed_trades(store, 25, -1.0, risk=0.005)                    # 0.995**25 -> ~11.8% просадки > 10%
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert st.criteria[CRIT_DAYS].passed and st.criteria[CRIT_TRADES].passed
    dd = st.criteria[CRIT_DRAWDOWN]
    assert not dd.passed and dd.actual == pytest.approx(1 - 0.995 ** 25)
    assert not st.all_passed and len(st.blockers) == 1


def test_no_closed_trades_fails_closed_even_with_many_open(store):
    started_ago(store, days=40)
    seed_trades(store, 0, 0.0, n_open=25)
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert st.criteria[CRIT_TRADES].passed
    assert not st.criteria[CRIT_DRAWDOWN].passed and st.criteria[CRIT_DRAWDOWN].actual is None


def test_thresholds_come_from_config(store):
    started_ago(store, days=5)
    seed_trades(store, 3, -1.0, risk=0.01)                      # просадка ~2.97%
    loose = cfg().with_overrides({("gate", CRIT_DAYS): 5, ("gate", CRIT_TRADES): 3,
                                  ("gate", CRIT_DRAWDOWN): 0.05})
    assert check_gate_criteria(SYMBOL, loose, store, now=NOW).all_passed
    strict = loose.with_overrides({("gate", CRIT_DRAWDOWN): 0.02})
    st = check_gate_criteria(SYMBOL, strict, store, now=NOW)
    assert not st.criteria[CRIT_DRAWDOWN].passed and st.criteria[CRIT_DAYS].passed


def test_gate_is_per_symbol(store):
    started_ago(store, days=40)
    seed_trades(store, 22, +1.0)
    assert check_gate_criteria(SYMBOL, cfg(), store, now=NOW).all_passed
    other = check_gate_criteria("GBPJPY", cfg(), store, now=NOW)
    assert not any(c.passed for c in other.criteria.values())


# ---------------------------------------------------------------------------
# Еквіті / просадка
# ---------------------------------------------------------------------------

def test_max_drawdown_math():
    assert max_drawdown([]) == 0.0
    assert max_drawdown([(1.0, 0.01), (2.0, 0.01)]) == 0.0                            # лише зростання
    assert max_drawdown([(-1.0, 0.01)] * 3) == pytest.approx(1 - 0.99 ** 3)
    # просадка міряється від піку, а не від старту: +3R, потім -1R, -1R
    eq = [1.03, 1.03 * 0.99, 1.03 * 0.99 * 0.99]
    assert max_drawdown([(3.0, 0.01), (-1.0, 0.01), (-1.0, 0.01)]) == pytest.approx((eq[0] - eq[2]) / eq[0])
    assert max_drawdown([(-200.0, 0.01)]) == 1.0                                        # еквіті <= 0 -> повна просадка


# ---------------------------------------------------------------------------
# Облік і симуляція dry-run угод
# ---------------------------------------------------------------------------

def test_mark_started_is_idempotent(store):
    assert store.mark_dryrun_started(SYMBOL, "2026-08-01T00:00:00+00:00") is True
    assert store.mark_dryrun_started(SYMBOL, "2026-09-29T00:00:00+00:00") is False
    assert store.get_dryrun_started_at(SYMBOL) == "2026-08-01T00:00:00+00:00"          # лічильник днів не скинуто


def test_record_dryrun_trade_is_idempotent(store):
    o = order("2026.03.02T09:30")
    assert live_gate.record_dryrun_trade(store, o, "2026.03.02T09:45", 0.005) is True
    assert live_gate.record_dryrun_trade(store, o, "2026.03.02T10:00", 0.005) is False
    assert store.count_dryrun_trades(SYMBOL) == 1
    assert store.get_open_dryrun_trades(SYMBOL)[0]["decided_bar_time"] == "2026.03.02T09:45"


def _open_short(store):
    live_gate.record_dryrun_trade(store, order("2026.03.02T09:30"), "2026.03.02T09:45", 0.005)


def _t(hh, mm):
    return datetime(2026, 3, 2, hh, mm)


def test_settle_take_profit_and_ignores_bars_up_to_decision(store):
    _open_short(store)
    bars = [
        bar(_t(9, 30)),
        bar(_t(9, 45), h=1.1020),                         # бар РІШЕННЯ зачепив би SL — але він ще не в майбутньому
        bar(_t(10, 0), l=1.0968),                         # TP short (1.0970)
    ]
    done = live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store)
    assert done == [{"bar_time": "2026.03.02T09:30", "exit_reason": "take_profit", "pnl_r": 3.0}]
    row = store.list_closed_dryrun_trades(SYMBOL)[0]
    assert row["exit_bar_time"] == "2026.03.02T10:00" and row["pnl_r"] == 3.0
    assert store.get_open_dryrun_trades(SYMBOL) == []


def test_settle_stop_loss_and_same_bar_is_pessimistic(store):
    _open_short(store)
    bars = [bar(_t(9, 45)), bar(_t(10, 0), h=1.1012, l=1.0965)]       # і SL, і TP в одному барі -> SL
    done = live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store)
    assert done[0]["exit_reason"] == "stop_loss" and done[0]["pnl_r"] == -1.0


def test_settle_time_stop_at_deadline(store):
    _open_short(store)                                                 # дедлайн = 09:30 + 20 барів M15 = 14:30
    bars = [bar(_t(9, 45))] + [bar(_t(9, 45) + timedelta(minutes=15 * k)) for k in range(1, 19)]
    assert live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store) == []      # до дедлайну — відкрита
    bars.append(bar(_t(14, 30), c=1.0995))
    done = live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store)
    assert done[0]["exit_reason"] == "time_stop"
    assert done[0]["pnl_r"] == pytest.approx((1.1000 - 1.0995) / 0.0010)          # short: +0.5R


def test_settle_still_open_and_repeat_calls_change_nothing(store):
    _open_short(store)
    assert live_gate.settle_dryrun_trades(SYMBOL, [bar(_t(9, 45))], cfg(), store) == []           # немає барів після рішення
    bars = [bar(_t(9, 45)), bar(_t(10, 0))]
    assert live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store) == []                       # SL/TP не зачеплено
    bars.append(bar(_t(10, 15), l=1.0960))
    assert len(live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store)) == 1
    assert live_gate.settle_dryrun_trades(SYMBOL, bars, cfg(), store) == []                       # вдруге — порожньо
    assert live_gate.settle_dryrun_trades(SYMBOL, [], cfg(), store) == []


def test_long_trade_settles_with_correct_direction(store):
    live_gate.record_dryrun_trade(store, order("2026.03.02T09:30", direction=1, entry=1.1000, sl=1.0990, tp=1.1030),
                                  "2026.03.02T09:45", 0.005)
    done = live_gate.settle_dryrun_trades(SYMBOL, [bar(_t(9, 45)), bar(_t(10, 0), h=1.1031)], cfg(), store)
    assert done[0]["exit_reason"] == "take_profit" and done[0]["pnl_r"] == 3.0


def test_end_to_end_simulated_trades_feed_the_gate(store):
    """settle -> еквіті -> gate: закриті симулятором угоди реально рахуються в просадку."""
    started_ago(store, days=40)
    for i in range(22):
        bt = fmt(T0 + timedelta(hours=i))
        decided = fmt(T0 + timedelta(hours=i, minutes=15))
        live_gate.record_dryrun_trade(store, order(bt), decided, 0.005)
        nxt = T0 + timedelta(hours=i, minutes=30)
        hit = bar(nxt, l=1.0965) if i % 2 == 0 else bar(nxt, h=1.1015)                # TP / SL по черзі
        live_gate.settle_dryrun_trades(SYMBOL, [bar(T0 + timedelta(hours=i, minutes=15)), hit], cfg(), store)
    st = check_gate_criteria(SYMBOL, cfg(), store, now=NOW)
    assert st.closed_trades == 22 and st.total_r == pytest.approx(11 * 3.0 - 11)
    assert st.all_passed


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

def test_default_settings_yaml_has_gate_section_with_spec_defaults():
    c = cfg()
    assert c.get("gate", "min_dryrun_days") == 30
    assert c.get("gate", "min_dryrun_trades") == 20
    assert c.get("gate", "max_dryrun_drawdown_pct") == 0.10
    p = live_gate.gate_params(c)
    assert (p.min_days, p.min_trades, p.max_drawdown) == (30, 20, 0.10)


def test_missing_gate_section_falls_back_to_spec_defaults():
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw.pop("gate")
    p = live_gate.gate_params(AppConfig(raw, "h", DEFAULT_CONFIG_PATH))
    assert (p.min_days, p.min_trades, p.max_drawdown) == (30, 20, 0.10)


@pytest.mark.parametrize("key,bad", [
    (CRIT_DAYS, 0), (CRIT_DAYS, 1.5), (CRIT_DAYS, True), (CRIT_TRADES, -1), (CRIT_TRADES, "20"),
    (CRIT_DRAWDOWN, 0), (CRIT_DRAWDOWN, 1.5), (CRIT_DRAWDOWN, -0.1), (CRIT_DRAWDOWN, "0.1"),
])
def test_invalid_gate_values_rejected(key, bad):
    with pytest.raises(ValueError, match="gate"):
        cfg().with_overrides({("gate", key): bad})


# ---------------------------------------------------------------------------
# Дашборд читає gate (dashboard/data_access.load_gate_view, Етап 3 -> 5)
# ---------------------------------------------------------------------------

def test_dashboard_gate_view_fresh_start_blocks_live(store):
    store.mark_dryrun_started(SYMBOL)                              # старт «зараз»
    view = da.load_gate_view(SYMBOL, cfg(), store)
    assert view.available and not view.all_passed
    assert [n for n, _, _ in view.rows] == [CRIT_DAYS, CRIT_TRADES, CRIT_DRAWDOWN]
    assert not any(ok for _, ok, _ in view.rows)
    assert all(detail for _, _, detail in view.rows)               # дашборд показує, ЧОМУ саме не пройдено


def test_dashboard_gate_view_unlocks_live_when_all_green(store):
    store.mark_dryrun_started(SYMBOL, (datetime.now(timezone.utc) - timedelta(days=45)).isoformat())
    seed_trades(store, 22, +1.0)
    view = da.load_gate_view(SYMBOL, cfg(), store)
    assert view.available and view.all_passed and all(ok for _, ok, _ in view.rows)
