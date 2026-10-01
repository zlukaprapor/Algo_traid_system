"""Діагностика: чому бектест дає 0 угод. Воронка відсіву на вікні історії.

    python tools/diag_funnel.py --symbol EURUSD --files-dir "<MT5 Files>" --days 365
    python tools/diag_funnel.py --symbol EURUSD --files-dir "<MT5 Files>" --days 365 --eps 15 --sl-offset 15

--eps / --sl-offset перевизначають levels.eps_points / risk.sl_tech_offset_points (лише в пам'яті,
settings.yaml не змінюється).
"""
import argparse, os, sys, tempfile
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.calibrate import load_symbol_data, slice_bars
from backtest import engine as _engine
from backtest.engine import run_backtest
from collections import Counter
from config.symbol_configs import DEFAULT_CONFIG_PATH, AppConfig
from state.store import StateStore


import random
from collections import defaultdict
from backtest.engine import simulate_trade_outcome


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _trade_report(trades, m15s, cfg, sc):
    pip = sc.point_size * 10
    print("\n=== РОЗБІР УГОД ===")
    rr = [t.rr_planned for t in trades]
    sl_pips = [abs(t.entry_price - t.stop_loss) / pip for t in trades]
    tp_pips = [abs(t.take_profit - t.entry_price) / pip for t in trades]
    print(f"угод {len(trades)}; план RR: сер. {_mean(rr):.2f}, медіана {sorted(rr)[len(rr)//2]:.2f}, макс {max(rr):.1f}")
    print(f"стоп (піпси): сер. {_mean(sl_pips):.1f}, медіана {sorted(sl_pips)[len(sl_pips)//2]:.1f}; "
          f"до TP (піпси): сер. {_mean(tp_pips):.1f}, медіана {sorted(tp_pips)[len(tp_pips)//2]:.1f}")
    print(f"беззбитковий WR при сер. RR={_mean(rr):.2f}: {1/(1+_mean(rr)):.1%}")
    by = defaultdict(list)
    for t in trades:
        by[("exit", t.exit_reason)].append(t.pnl_r)
        by[("тип", t.signal_type)].append(t.pnl_r)
        by[("напрям", "long" if t.direction > 0 else "short")].append(t.pnl_r)
    for (kind, name), v in sorted(by.items()):
        print(f"  {kind:7s} {name:22s} n={len(v):4d}  exp={_mean(v):+.3f}R  WR={sum(x > 0 for x in v)/len(v):.1%}")

    # Контроль: ТА САМА геометрія (SL/TP-відстані, напрям), але вхід на випадковому барі за ринком (close).
    rng = random.Random(1)
    null_r, null_exits = [], defaultdict(int)
    idxs = list(range(30, len(m15s) - 40))
    for t in trades:
        d = abs(t.entry_price - t.stop_loss)
        tpd = abs(t.take_profit - t.entry_price)
        for _ in range(10):
            k = rng.choice(idxs)
            e = m15s[k].close
            sl = e - t.direction * d
            tp = e + t.direction * tpd
            tr, _ = simulate_trade_outcome(
                symbol="X", direction=t.direction, signal_type="null", entry_bar_time=m15s[k].bar_time_raw,
                entry_price=e, stop_loss=sl, take_profit=tp, delta_sl=d, rr_planned=tpd / d,
                ml_probability=0.0, tau=0.0, m15_bars=m15s, start_index=k + 1, config=cfg,
            )
            if tr:
                null_r.append(tr.pnl_r)
                null_exits[tr.exit_reason] += 1
    if null_r:
        print(f"\nКОНТРОЛЬ (випадковий вхід, та сама геометрія і правила виходу): n={len(null_r)} "
              f"exp={_mean(null_r):+.3f}R WR={sum(x > 0 for x in null_r)/len(null_r):.1%} виходи={dict(null_exits)}")
        print("  -> якщо контроль ≈ стратегії, переваги у сигналу немає: різницю дає геометрія/правила виходу.")

ap = argparse.ArgumentParser()
ap.add_argument("--symbol", default="EURUSD")
ap.add_argument("--files-dir", type=Path, default=None)
ap.add_argument("--days", type=int, default=365)
ap.add_argument("--eps", type=float, default=None)
ap.add_argument("--sl-offset", type=float, default=None)
ap.add_argument("--no-refresh", action="store_true", help="вимкнути періодичну перебудову рівнів (поведінка до Етапу 6)")
ap.add_argument("--impulse-unit", choices=["adr", "avg_bar"], default=None)
a = ap.parse_args()

cfg = AppConfig.load(DEFAULT_CONFIG_PATH)
ov = {}
if a.eps is not None:
    ov[("levels", "eps_points")] = a.eps
if a.sl_offset is not None:
    ov[("risk", "sl_tech_offset_points")] = a.sl_offset
if a.no_refresh:
    ov[("levels", "refresh_every_h1_bars")] = 0
if a.impulse_unit:
    ov[("confirmation", "impulse_unit")] = a.impulse_unit
if ov:
    cfg = cfg.with_overrides(ov)

files_dir = a.files_dir or Path(os.path.expanduser(os.environ.get("MT5_FILES_DIR") or str(cfg.mt5_files_dir)))
h1, m15 = load_symbol_data(cfg, [a.symbol], files_dir)[a.symbol]
end = m15[-1].bar_time_dt + timedelta(minutes=15)
start = end - timedelta(days=a.days)
warm = int(cfg.get("calibration", "warmup_days"))
h1s, m15s = slice_bars(h1, m15, start, end, warm)
sc = cfg.symbol(a.symbol)
print(f"{a.symbol}: M15 {len(m15s)} барів, H1 {len(h1s)} (з прогрівом {warm} дн)")
print(f"eps = {sc.price_delta(cfg.get('levels','eps_points')):.6f} у цінi, "
      f"sl_offset = {sc.price_delta(cfg.get('risk','sl_tech_offset_points')):.6f}")

_cnt = Counter()
_orig = _engine.pattern_classifier.classify_pattern
def _wrap(*args, **kw):
    _cnt['classify_calls'] += 1
    r = _orig(*args, **kw)
    if r:
        _cnt['candidates'] += 1
        _cnt[f'candidate_{r.signal_type}'] += 1
    return r
_engine.pattern_classifier.classify_pattern = _wrap

# Розподіл імпульсу серед переможців tie-break (ті, що доходять до Модуля 4)
_imp_adr, _imp_bar, _adr_vals = [], [], []
_orig_confirm = _engine.confirm_and_log
def _confirm_wrap(winner, m15_bars, h1_bars, config, symbol, logger=None, adr=None):
    res = _orig_confirm(winner, m15_bars, h1_bars, config, symbol, logger, adr=adr)
    if res.status != "pending" and adr:
        i = winner.signal_index
        w = int(config.get("confirmation", "confirmation_window_bars"))
        last = min(i + w, len(m15_bars) - 1)
        best_I = max((abs(m15_bars[j].close - m15_bars[i].close) for j in range(i + 1, last + 1)), default=0.0)
        lo = max(0, i - 20)
        bars_ = m15_bars[lo:i] or [m15_bars[i]]
        avg_bar = sum(b.high - b.low for b in bars_) / len(bars_)
        _imp_adr.append(best_I / adr)
        _imp_bar.append(best_I / avg_bar if avg_bar else 0.0)
        _adr_vals.append(adr)
    return res
_engine.confirm_and_log = _confirm_wrap

def _pct(xs, qs=(50, 75, 90, 95, 99, 100)):
    xs = sorted(xs)
    return {q: round(xs[min(len(xs) - 1, int(len(xs) * q / 100))], 3) for q in qs} if xs else {}

with tempfile.TemporaryDirectory() as d:
    store = StateStore(Path(d) / "diag.db")
    try:
        res = run_backtest(a.symbol, h1s, m15s, cfg, store)
        lv = store.get_active_levels(a.symbol)
        print(f"активних рівнів у кінці: {len(lv)}")
        print("рівні (ціна, тип, дотики, сила):")
        for r in list(lv)[:8]:
            print("  ", {k: r[k] for k in r.keys() if k in ("price","level_type","touches","strength")})
        last = m15s[-1].close
        first = m15s[0].close
        prices = sorted(r["price"] for r in lv)
        if prices:
            near = min(prices, key=lambda x: abs(x - last))
            print(f"ціна: початок вікна {first:.5f}, кінець {last:.5f}; діапазон вікна "
                  f"{min(b.low for b in m15s):.5f}..{max(b.high for b in m15s):.5f}")
            print(f"рівні: {prices[0]:.5f}..{prices[-1]:.5f}; найближчий до кінцевої ціни {near:.5f} "
                  f"(відстань {abs(near-last)/sc.point_size/10:.0f} піпсів); "
                  f"у межах 50 піпсів від ціни: {sum(abs(x-last) <= 50*10*sc.point_size for x in prices)}")
        print(f"classify_pattern викликів: {_cnt['classify_calls']}; кандидатів: {_cnt['candidates']}")
        for k in sorted(k for k in _cnt if k.startswith("candidate_")):
            print(f"   {k[10:]}: {_cnt[k]}")
        if _imp_adr:
            avg_adr_pips = sum(_adr_vals) / len(_adr_vals) / sc.point_size / 10
            print(f"переможців дійшло до підтвердження: {len(_imp_adr)}; середній ADR ≈ {avg_adr_pips:.0f} піпсів")
            print(f"  імпульс у ADR     (I/ADR), процентилі: {_pct(_imp_adr)}")
            print(f"  імпульс у сер.барі M15 (I/avg_bar), процентилі: {_pct(_imp_bar)}")
            for k in (0.25, 0.5, 1.0, 2.0):
                print(f"  частка з I/ADR >= {k}: {sum(x >= k for x in _imp_adr) / len(_imp_adr):.1%}")
            for k in (1.0, 2.0, 3.0, 4.0):
                print(f"  частка з I/avg_bar >= {k}: {sum(x >= k for x in _imp_bar) / len(_imp_bar):.1%}")
        print(f"угод: {len(res.trades)}; відкрито в кінці: {res.open_at_end}")
        print("воронка відсіву (причина -> к-сть):")
        for k, v in sorted(res.rejected_counts.items(), key=lambda kv: -kv[1]):
            print(f"  {k}: {v}")
        if res.trades:
            r = [t.pnl_r for t in res.trades]
            print(f"expectancy {sum(r)/len(r):.3f} R, WR {sum(x>0 for x in r)/len(r):.1%}")
            _trade_report(res.trades, m15s, cfg, sc)
    finally:
        store.close()
