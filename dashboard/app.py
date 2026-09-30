"""
Етап 3 — dashboard/app.py [Архітектурне рішення] (§8, §10 крок 13)

Streamlit-дашборд. Лише ЧИТАЄ готові артефакти (CSV / status.json / pipeline_*.jsonl /
SQLite) — нічого не рахує заново. Єдиний запис — прапорці на сторінці «Керування»
(`symbol_enabled`, `symbol_mode`, `runtime_flags`), які runner перевіряє на кожному M15-барі.

Запуск (з кореня проєкту — відносні шляхи з settings.yaml рахуються від нього):

    python main.py --dashboard            # рекомендовано: рушій + дашборд однією командою
    streamlit run dashboard/app.py        # лише дашборд (напр. перегляд без запущеного рушія)

Директорії (MT5 Files / logs / SQLite) — у сайдбарі; дефолти: `MT5_FILES_DIR` >
`paths.mt5_files_dir`, `paths.logs_dir`, `paths.state_db`. Якщо main.py запущено з
`--files-dir`, вкажи ту саму директорію тут. Порожні/відсутні файли й таблиці
(перший запуск системи) — не помилка: сторінки показують «немає даних».

Сторінки: Огляд · Графік · Журнал рішень · Ризик/PnL · Керування.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:               # `streamlit run` кладе в sys.path лише dashboard/
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from config.symbol_configs import DEFAULT_CONFIG_PATH, AppConfig  # noqa: E402
from dashboard import data_access as da  # noqa: E402
from state.store import EMERGENCY_STOP_FLAG, StateStore  # noqa: E402

st.set_page_config(page_title="Gerchik Signal Engine", page_icon="📈", layout="wide")

PAGES = ["Огляд", "Графік", "Журнал рішень", "Ризик/PnL", "Керування"]
REFRESH_CHOICES = {"вимкнено": 0, "5 с": 5, "10 с": 10, "30 с": 30}
CONFIG_SECTIONS = [
    "risk", "money_management", "portfolio_risk", "scoring", "confirmation",
    "levels", "sessions", "execution", "trade_lifecycle", "watcher", "broker",
]
_RESULT_ICON = {"passed": "✅", "rejected": "❌", "skipped": "⏭"}
_UP, _DOWN = "#26a69a", "#ef5350"


# ---------------------------------------------------------------------------
# Контекст, кеші, дрібні хелпери
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    config: AppConfig
    files_dir: Path
    logs_dir: Path
    db_path: Path
    refresh_s: int


@st.cache_resource
def _load_config(path: str, mtime: float) -> AppConfig:      # mtime — лише ключ кешу
    return AppConfig.load(path)


def get_config() -> AppConfig:
    p = Path(os.environ.get("GERCHIK_CONFIG") or DEFAULT_CONFIG_PATH)   # main.py --dashboard передає свій --config
    return _load_config(str(p), p.stat().st_mtime)


@st.cache_resource
def get_writer_store(db_path: str) -> StateStore:
    """Запис прапорців керування. НЕ Singleton `StateStore.instance()` — дашборд це окремий
    процес зі своїм з'єднанням (WAL дозволяє кілька процесів; записи короткі, BEGIN IMMEDIATE)."""
    return StateStore(db_path)


@st.cache_data(ttl=3, show_spinner=False)
def _tail(path: str, n: int) -> pd.DataFrame:
    return da.tail_csv(Path(path), n)


@st.cache_data(ttl=3, show_spinner=False)
def _pipeline(logs_dir: str, days: tuple[str, ...]) -> pd.DataFrame:
    return da.load_pipeline(Path(logs_dir), list(days))


def _abs(p: str) -> Path:
    path = Path(os.path.expanduser(p))
    return path if path.is_absolute() else ROOT / path


def _s(v: Any) -> str:
    """None/NaN -> '' (значення з DataFrame після load_pipeline бувають NaN)."""
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return str(v)


def _pct(x: Any, nd: int = 2) -> str:
    try:
        return f"{float(x) * 100:.{nd}f}%"
    except (TypeError, ValueError):
        return "н/д"


def _age(dt: Optional[datetime]) -> str:
    if dt is None:
        return "файл відсутній"
    secs = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    if secs < 90:
        rel = f"{secs} с тому"
    elif secs < 5400:
        rel = f"{secs // 60} хв тому"
    elif secs < 172800:
        rel = f"{secs // 3600} год тому"
    else:
        rel = f"{secs // 86400} дн тому"
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} UTC ({rel})"


def _run(page: Callable[[Ctx], None], ctx: Ctx, auto_refresh: bool = True) -> None:
    """З автооновленням — сторінка як fragment (перемальовується лише вона, не весь застосунок);
    без нього — звичайний виклик."""
    if not (auto_refresh and ctx.refresh_s):
        page(ctx)                                        # звичайний повний rerun
        return
    st.fragment(page, run_every=ctx.refresh_s)(ctx)


def _direction_label(d: Any) -> str:
    try:
        return "long" if float(d) > 0 else "short"
    except (TypeError, ValueError):
        return "?"


# ---------------------------------------------------------------------------
# Сторінка «Огляд»
# ---------------------------------------------------------------------------

def page_overview(ctx: Ctx) -> None:
    symbols = list(ctx.config.symbols)
    control = da.get_control_state(ctx.db_path, symbols)
    for symbol, sc in ctx.config.symbols.items():
        with st.container(border=True):
            st.subheader(symbol)
            c_price, c_files, c_pos, c_state = st.columns([1.2, 2, 2, 1.6])

            m15_path = da.price_csv_path(ctx.files_dir, symbol, "M15")
            tail = _tail(str(m15_path), 3)
            last_close: Optional[float] = None
            with c_price:
                if tail.empty:
                    st.metric("Остання ціна", "н/д")
                    st.caption("немає барів у M15 CSV")
                else:
                    last_close = float(tail.iloc[-1]["close"])
                    delta = None
                    if len(tail) > 1:
                        delta = f"{(last_close - float(tail.iloc[-2]['close'])) / sc.point_size:+.1f} п."
                    st.metric("Остання ціна (M15 close)", f"{last_close:.{sc.digits}f}", delta)
                    st.caption(f"бар {tail.iloc[-1]['datetime']}")

            with c_files:
                st.markdown("**Оновлення файлів**")
                for tf in ("M15", "H1"):
                    st.caption(f"{tf}: {_age(da.file_mtime(da.price_csv_path(ctx.files_dir, symbol, tf)))}")

            with c_pos:
                st.markdown("**Позиція** (`_status.json`)")
                status = da.read_status(ctx.files_dir, symbol)
                if status is None:
                    st.caption(f"файл відсутній · {_age(None)}")
                elif "_parse_error" in status:
                    st.warning(f"status.json не парситься: {status['_parse_error']}")
                else:
                    if status.get("position_open") is True:
                        st.success(f"🟢 відкрита · ticket {status.get('ticket', '?')} · {status.get('opened_at', '')}")
                    else:
                        st.caption("⚪ позиції немає")
                    st.caption(f"файл: {_age(da.file_mtime(ctx.files_dir / f'{symbol}_status.json'))}")
                    with st.expander("status.json"):
                        st.json(status)

            with c_state:
                st.markdown("**Стан символу**")
                if control.emergency_stop:
                    st.error("🛑 аварійна зупинка")
                elif not control.enabled.get(symbol, True):
                    st.warning("⏸ вимкнено")
                else:
                    st.success("▶ активний")
                mode = control.mode.get(symbol)
                st.caption({"dry_run": "режим: DRY-RUN (з дашборда)", "live": "режим: LIVE дозволено"}.get(
                    mode, "режим: за запуском main.py"))

            levels = da.get_active_levels(ctx.db_path, symbol)
            st.markdown(f"**Активні рівні** ({len(levels)})")
            if levels.empty:
                st.info("Активних рівнів немає (перший запуск або ще не збудовано Модулем 2).")
            else:
                view = pd.DataFrame({
                    "ціна": levels["price"],
                    "тип": levels["level_type"],
                    "σ(L)": levels["strength"].round(3),
                    "дотиків": levels["touches"],
                    "хибних пробоїв": levels["false_breakouts"],
                    "паранормальний": levels["is_paranormal"].astype(bool),
                    "останній дотик": levels["last_touch_time"],
                })
                if last_close is not None:
                    view.insert(1, "Δ від ціни, п.", ((levels["price"] - last_close) / sc.point_size).round(1))
                st.dataframe(view, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Сторінка «Графік»
# ---------------------------------------------------------------------------

def _candle_chart(
    df: pd.DataFrame, levels: pd.DataFrame, signal: Optional[dict], sig_points: pd.DataFrame,
    digits: int, height: int = 540,
) -> alt.LayerChart:
    fmt = f".{digits}f"
    prices = [float(df["low"].min()), float(df["high"].max())]
    if signal:
        prices += [float(signal[k]) for k in ("entry_price", "stop_loss", "take_profit")
                   if _s(signal.get(k)) != "" and float(signal[k]) > 0]
    lo, hi = min(prices), max(prices)
    pad = (hi - lo) * 0.05 or 10 ** -digits
    scale = alt.Scale(domain=[lo - pad, hi + pad], zero=False, nice=False)
    bar_size = max(1.0, min(14.0, 900.0 / max(len(df), 1) * 0.6))

    data = df[["t", "datetime", "open", "high", "low", "close", "tick_volume"]]
    base = alt.Chart(data).encode(
        x=alt.X("t:T", title=None),
        color=alt.condition("datum.open <= datum.close", alt.value(_UP), alt.value(_DOWN)),
        tooltip=[
            alt.Tooltip("datetime:N", title="Час"),
            alt.Tooltip("open:Q", title="O", format=fmt), alt.Tooltip("high:Q", title="H", format=fmt),
            alt.Tooltip("low:Q", title="L", format=fmt), alt.Tooltip("close:Q", title="C", format=fmt),
            alt.Tooltip("tick_volume:Q", title="Обсяг"),
        ],
    )
    layers: list[alt.Chart] = [
        base.mark_rule().encode(y=alt.Y("low:Q", scale=scale, title=None), y2="high:Q"),
        base.mark_bar(size=bar_size).encode(y=alt.Y("open:Q", scale=scale), y2="close:Q"),
    ]

    if not levels.empty:
        lv = levels[["price", "level_type", "strength", "touches", "false_breakouts"]]
        layers.append(
            alt.Chart(lv).mark_rule(clip=True, strokeDash=[6, 4], opacity=0.85).encode(
                y=alt.Y("price:Q", scale=scale),
                color=alt.Color(
                    "level_type:N", title="Рівень",
                    scale=alt.Scale(domain=["support", "resistance"], range=["#2e7d32", "#c62828"]),
                ),
                tooltip=[
                    alt.Tooltip("level_type:N", title="Тип"), alt.Tooltip("price:Q", title="Ціна", format=fmt),
                    alt.Tooltip("strength:Q", title="σ(L)", format=".3f"), alt.Tooltip("touches:Q", title="Дотиків"),
                    alt.Tooltip("false_breakouts:Q", title="Хибних пробоїв"),
                ],
            )
        )

    if not sig_points.empty:
        layers.append(
            alt.Chart(sig_points).mark_point(filled=True, size=110, clip=True).encode(
                x=alt.X("t:T"), y=alt.Y("entry_price:Q", scale=scale),
                shape=alt.Shape("dir:N", title="Напрямок", scale=alt.Scale(
                    domain=["long", "short"], range=["triangle-up", "triangle-down"])),
                color=alt.Color("status:N", title="Сигнал", scale=alt.Scale(
                    domain=["прийнято", "відхилено"], range=["#1976d2", "#9e9e9e"])),
                tooltip=[
                    alt.Tooltip("bar_time:N", title="bar_time"), alt.Tooltip("signal_type:N", title="Тип"),
                    alt.Tooltip("entry_price:Q", title="Entry", format=fmt), alt.Tooltip("rr:Q", title="RR", format=".2f"),
                ],
            )
        )

    if signal:
        t0 = pd.to_datetime(signal["bar_time"], format=da.BAR_TIME_FORMAT, errors="coerce")
        t_min, t_max = df["t"].min(), df["t"].max()
        if pd.isna(t0) or t0 < t_min:
            t0 = t_min
        t1 = max(t_max, t0)
        lines = pd.DataFrame([
            {"kind": k, "price": float(signal[f]), "x0": t0, "x1": t1}
            for k, f in (("Entry", "entry_price"), ("SL", "stop_loss"), ("TP", "take_profit"))
            if _s(signal.get(f)) != "" and float(signal[f]) > 0
        ])
        if not lines.empty:
            layers.append(
                alt.Chart(lines).mark_rule(strokeWidth=2).encode(
                    x=alt.X("x0:T"), x2="x1:T", y=alt.Y("price:Q", scale=scale),
                    color=alt.Color("kind:N", title="Обраний сигнал", scale=alt.Scale(
                        domain=["Entry", "SL", "TP"], range=["#1976d2", "#d32f2f", "#2e7d32"])),
                    tooltip=[alt.Tooltip("kind:N", title=""), alt.Tooltip("price:Q", title="Ціна", format=fmt)],
                )
            )

    return (
        alt.layer(*layers)
        .resolve_scale(color="independent", shape="independent")
        .properties(height=height)
        .interactive()
    )


def page_chart(ctx: Ctx) -> None:
    symbols = list(ctx.config.symbols)
    c1, c2, c3, c4 = st.columns([1.2, 1, 2, 1.4])
    symbol = c1.selectbox("Символ", symbols, key="chart_symbol")
    tf = c2.radio("ТФ", ["M15", "H1"], horizontal=True, key="chart_tf")
    n_bars = c3.slider("Барів на графіку", 50, 1000, 200, step=50, key="chart_bars")
    days_back = c4.number_input("Днів журналу для сигналів", 1, 30, 3, key="chart_days")
    show_levels = st.checkbox("Показати активні рівні", value=True, key="chart_levels")
    sc = ctx.config.symbol(symbol)

    df = _tail(str(da.price_csv_path(ctx.files_dir, symbol, tf)), int(n_bars))
    if df.empty:
        st.info(f"Немає даних: {da.price_csv_path(ctx.files_dir, symbol, tf)}")
        return

    levels = da.get_active_levels(ctx.db_path, symbol) if show_levels else pd.DataFrame()
    log_days = da.list_log_days(ctx.logs_dir)[: int(days_back)]
    sigs = da.extract_signals(_pipeline(str(ctx.logs_dir), tuple(log_days))) if log_days else pd.DataFrame()
    sigs = sigs[sigs["symbol"] == symbol].reset_index(drop=True) if not sigs.empty else sigs

    selected: Optional[dict] = None
    sig_points = pd.DataFrame()
    if not sigs.empty:
        idxs = list(sigs.index)

        def _label(i: int) -> str:
            r = sigs.loc[i]
            rr = pd.to_numeric(r["rr"], errors="coerce")
            return (f"{r['bar_time']} · {r['signal_type']} · {_direction_label(r['direction']).upper()} · "
                    f"{'✅' if r['accepted'] else '❌'} · RR {'н/д' if pd.isna(rr) else f'{rr:.2f}'}")

        default = next((k for k, i in enumerate(idxs) if bool(sigs.loc[i, "accepted"])), 0)
        pick = st.selectbox("Обраний сигнал (Entry/SL/TP на графіку)", [None, *idxs], index=default + 1,
                            format_func=lambda i: "— не показувати —" if i is None else _label(i), key="chart_signal")
        if pick is not None:
            selected = sigs.loc[pick].to_dict()

        pts = sigs.copy()
        pts["t"] = pd.to_datetime(pts["bar_time"], format=da.BAR_TIME_FORMAT, errors="coerce")
        pts = pts[(pts["t"] >= df["t"].min()) & (pts["t"] <= df["t"].max())]
        pts["dir"] = pts["direction"].map(_direction_label)
        pts["status"] = pts["accepted"].map({True: "прийнято", False: "відхилено"})
        sig_points = pts[["t", "bar_time", "signal_type", "entry_price", "rr", "dir", "status"]]

    st.altair_chart(_candle_chart(df, levels, selected, sig_points, sc.digits), width="stretch")
    st.caption("Скрол/перетягування — масштаб і зсув. Рівні поза видимим діапазоном цін обрізаються (див. таблицю нижче).")

    if show_levels and not levels.empty:
        with st.expander(f"Активні рівні ({len(levels)})"):
            st.dataframe(levels[["price", "level_type", "strength", "touches", "false_breakouts",
                                 "is_paranormal", "last_touch_time"]], hide_index=True, width="stretch")
    st.markdown("**Останні сигнали** (Модуль 10, `decision_engine`)")
    if sigs.empty:
        st.info("Немає записів Модуля 10 у журналі за обраний період.")
    else:
        st.dataframe(sigs.drop(columns=["ts"]), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Сторінка «Журнал рішень»
# ---------------------------------------------------------------------------

def _render_chain(chain: dict[float, list[dict]]) -> None:
    for m in [*da.CHAIN_ORDER, *[k for k in chain if k not in da.CHAIN_ORDER]]:
        title = f"Модуль {da.fmt_module(m)} · {da.MODULE_TITLES.get(m, '')}"
        recs = chain.get(m, [])
        if not recs:
            if m != 1:                                   # Модуль 1 пише лише помилки — порожнім не показуємо
                st.markdown(f"⚪ **{title}** — :gray[немає запису]")
            continue
        for rec in recs:
            result, reason = _s(rec.get("result")), _s(rec.get("reason"))
            label = f"{_RESULT_ICON.get(result, '•')} {title} — {result}" + (f" · {reason}" if reason else "")
            with st.expander(label, expanded=(result == "rejected")):
                checks = rec.get("checks") or []
                if checks:
                    cdf = pd.DataFrame(checks)
                    for col in ("name", "value", "threshold"):
                        cdf[col] = cdf[col].map(_s) if col in cdf else ""
                    cdf["passed"] = cdf["passed"].map(lambda p: "✅" if p is True else ("❌" if p is False else ""))
                    st.dataframe(cdf[["name", "value", "threshold", "passed"]], hide_index=True, width="stretch")
                else:
                    st.caption("checks порожні")
                extra = {k: rec[k] for k in ("event", "signal_type", "direction", "entry_price", "stop_loss",
                                            "take_profit", "rr", "ml_probability", "tau", "accepted",
                                            "ack_status", "ticket", "fill_price") if _s(rec.get(k)) != ""}
                if extra:
                    st.json(extra)
                st.caption(f"ts {_s(rec.get('ts'))} · tf {_s(rec.get('tf'))} · config {_s(rec.get('config_version'))}")


def page_journal(ctx: Ctx) -> None:
    all_days = da.list_log_days(ctx.logs_dir)
    if not all_days:
        st.info(f"Журналу ще немає: {ctx.logs_dir}/pipeline_*.jsonl")
        return
    day = st.selectbox("День журналу", all_days, key="journal_day")
    df_all = _pipeline(str(ctx.logs_dir), tuple(da.adjacent_days(all_days, day)))
    df_day = df_all[df_all["file_day"] == day]
    if df_day.empty:
        st.info("Файл дня порожній.")
        return

    mod_labels = sorted({da.fmt_module(m) for m in df_day["module"]}, key=float)
    f1, f2, f3, f4 = st.columns([2, 2, 2, 3])
    sym_sel = f1.multiselect("Символ", sorted(df_day["symbol"].dropna().unique()), key="j_sym")
    mod_sel = f2.multiselect("Модуль", mod_labels, key="j_mod")
    res_sel = f3.multiselect("Результат", ["passed", "rejected", "skipped"], key="j_res")
    text = f4.text_input("Пошук у reason", key="j_text")

    view = df_day
    if sym_sel:
        view = view[view["symbol"].isin(sym_sel)]
    if mod_sel:
        view = view[view["module"].map(da.fmt_module).isin(mod_sel)]
    if res_sel:
        view = view[view["result"].isin(res_sel)]
    if text:
        view = view[view["reason"].fillna("").str.contains(text, case=False, regex=False)]
    view = view.sort_values("seq", ascending=False).head(3000).reset_index(drop=True)

    st.caption(f"Записів: {len(view)} (з {len(df_day)} за день; показано до 3000, новіші зверху). "
               "Клік по рядку — розгортає ланцюжок `bar_time + symbol`.")
    table = pd.DataFrame({
        "ts": view["ts"].map(_s), "symbol": view["symbol"].map(_s), "tf": view["tf"].map(_s),
        "bar_time": view["bar_time"].map(_s), "модуль": view["module"].map(da.fmt_module),
        "назва": view["module_name"].map(_s), "результат": view["result"].map(_s),
        "reason": view["reason"].map(_s),
    })
    event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"journal_table_{day}")

    key: Optional[tuple[str, str]] = None
    rows = event.selection.rows if event is not None else []
    if rows:
        r = view.iloc[rows[0]]
        key = (str(r["symbol"]), str(r["bar_time"]))
    else:
        keys = list(dict.fromkeys(zip(view["symbol"], view["bar_time"])))[:500]
        if keys:
            key = st.selectbox("…або обери ланцюжок вручну", keys, key="j_chain_pick",
                               format_func=lambda k: f"{k[0]} · {k[1]}")
    if key is None:
        return
    st.divider()
    st.subheader(f"Ланцюжок {key[0]} · {key[1]}")
    _render_chain(da.build_chain(df_all, key[0], key[1]))


# ---------------------------------------------------------------------------
# Сторінка «Ризик/PnL»
# ---------------------------------------------------------------------------

def _equity_frame(acks: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Крива з order_acks.executed. Пріоритет: `pnl_r` (реалізований R, порядок за closed_at) ->
    `pnl` (грошовий, якщо колонка з'явиться) -> кількість виконаних угод."""
    ex = acks[acks["status"] == "executed"].copy()
    if ex.empty:
        return pd.DataFrame(), ""
    col, label = None, "кумулятивна кількість виконаних угод (результати ще не записано)"
    for c, lab in (("pnl_r", "кумулятивний R (реалізований)"), ("pnl", "кумулятивний PnL")):
        if c in ex.columns and pd.to_numeric(ex[c], errors="coerce").notna().any():
            col, label = c, lab
            break
    tcol = "closed_at" if col == "pnl_r" and "closed_at" in ex.columns else "resolved_at"
    ex["t"] = pd.to_datetime(ex[tcol].fillna(ex["order_written_at"]), errors="coerce", utc=True)
    ex = ex.dropna(subset=["t"]).sort_values("t")
    ex["v"] = pd.to_numeric(ex[col], errors="coerce").fillna(0.0) if col else 1.0
    piv = ex.pivot_table(index="t", columns="symbol", values="v", aggfunc="sum").fillna(0.0).cumsum()
    piv["ВСЬОГО"] = piv.sum(axis=1)
    return piv, label


def page_risk(ctx: Ctx) -> None:
    cfg = ctx.config
    symbols = list(cfg.symbols)
    log_days = da.list_log_days(ctx.logs_dir)
    df_log = _pipeline(str(ctx.logs_dir), tuple(log_days[:3])) if log_days else pd.DataFrame()

    needs_recal, recal_reason = da.get_recalibration_flag(ctx.db_path)
    if needs_recal:
        st.warning(f"♻ Потребує перекалібрування ваг: {recal_reason}  (`python -m backtest.calibrate`)")

    st.subheader("Денний ризик і лічильники")
    days = da.list_trading_days(ctx.db_path)
    if not days:
        st.info("Ще немає записів `daily_risk_counters` (жодної прийнятої угоди).")
    day = st.selectbox("Торговий день (час брокера)", days, key="risk_day") if days else None
    daily = da.get_daily_risk(ctx.db_path, day) if day else {}
    losses = da.get_consecutive_losses(ctx.db_path)
    lim9 = {r["symbol"]: r for r in da.latest_by_module(df_log, 9)}
    max_trades = cfg.get("money_management", "trades_per_day")
    max_losses = cfg.get("money_management", "max_consecutive_losses")

    cols = st.columns(len(symbols))
    for col, symbol in zip(cols, symbols):
        with col, st.container(border=True):
            st.markdown(f"**{symbol}**")
            row = daily.get(symbol)
            used = float(row["used_risk_pct"]) if row else 0.0
            trades = int(row["trades_count"]) if row else 0
            limit = da.check_value(lim9[symbol], "daily_risk_limit_pct") if symbol in lim9 else None
            if isinstance(limit, (int, float)) and limit > 0:
                st.progress(min(1.0, used / limit), text=f"ризик {_pct(used)} з {_pct(limit)}")
            else:
                st.write(f"ризик {_pct(used)} (ліміт: немає запису Модуля 9 у журналі)")
            st.metric("Угод за день", f"{trades} / {max_trades}")
            lrow = losses.get(symbol)
            st.metric("Збитків поспіль", f"{lrow['count'] if lrow else 0} / {max_losses}",
                      help=f"останній результат: {lrow['last_trade_result'] if lrow else '—'}")

    st.subheader("Кореляційні групи (п. 12)")
    groups_cfg = cfg.get("portfolio_risk", "correlation_groups", default={}) or {}
    grp = da.latest_group_risk(df_log)
    rows = []
    for name, members in groups_cfg.items():
        rec = grp[grp["group"] == name].iloc[0] if (not grp.empty and (grp["group"] == name).any()) else None
        risk = rec["group_risk_pct"] if rec is not None else None
        mx = rec["max_group_risk_pct"] if rec is not None else cfg.get("portfolio_risk", "max_group_risk_pct")
        rows.append({
            "група": name, "символи": ", ".join(members), "ризик групи": _pct(risk) if risk is not None else "н/д",
            "ліміт": _pct(mx), "оновлено (bar_time)": rec["bar_time"] if rec is not None else "—",
        })
        if isinstance(risk, (int, float)) and isinstance(mx, (int, float)) and mx > 0:
            st.progress(min(1.0, abs(risk) / mx), text=f"{name}: {_pct(risk)} з {_pct(mx)}")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Значення — з останніх записів Модуля 9.5 у журналі (знакова сума direction·risk_pct по групі).")

    st.subheader("Виконані угоди / еквіті")
    acks = da.list_order_acks(ctx.db_path)
    if acks.empty:
        st.info("Немає записів `order_acks`.")
    else:
        m = acks["status"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("executed", int(m.get("executed", 0)))
        c2.metric("pending", int(m.get("pending", 0)))
        c3.metric("presumed_rejected_by_ea", int(m.get("presumed_rejected_by_ea", 0)))
        curve, what = _equity_frame(acks)
        if curve.empty:
            st.info("Ще немає виконаних угод для кривої.")
        else:
            st.line_chart(curve)
            st.caption(f"Крива: {what}.")

    st.subheader("Прийняті накази (RR / ймовірність)")
    sigs = da.extract_signals(df_log)
    acc = sigs[sigs["accepted"]] if not sigs.empty else sigs
    if acc.empty:
        st.info("Немає прийнятих наказів у журналі за останні дні.")
    else:
        st.metric("Середній RR прийнятих", f"{pd.to_numeric(acc['rr'], errors='coerce').mean():.2f}")
        st.dataframe(acc[["bar_time", "symbol", "signal_type", "direction", "entry_price", "stop_loss",
                          "take_profit", "rr", "ml_probability", "execution"]], hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Сторінка «Керування»
# ---------------------------------------------------------------------------

def _guarded(fn: Callable[[], None]) -> None:
    try:
        fn()
    except (sqlite3.Error, ValueError) as exc:
        st.toast(f"Не вдалось записати прапорець: {exc}", icon="⚠️")


def _cb_emergency(store: StateStore, on: bool) -> None:
    _guarded(lambda: store.set_runtime_flag(EMERGENCY_STOP_FLAG, "1" if on else "0"))


def _cb_enabled(store: StateStore, symbol: str, enabled: bool) -> None:
    _guarded(lambda: store.set_symbol_enabled(symbol, enabled))


def _cb_mode(store: StateStore, config: AppConfig, symbol: str, mode: str) -> None:
    if mode == "live":                        # повторна перевірка gate на стороні запису, не лише disabled у UI
        gate = da.load_gate_view(symbol, config, store)
        if not gate.all_passed:
            st.toast(f"Live для {symbol} заблоковано: {gate.note or 'критерії gate не виконані'}", icon="🔒")
            return
    _guarded(lambda: store.set_symbol_mode(symbol, mode))


def page_control(ctx: Ctx) -> None:
    cfg = ctx.config
    store = get_writer_store(str(ctx.db_path))
    symbols = list(cfg.symbols)
    control = da.get_control_state(ctx.db_path, symbols)

    needs_recal, recal_reason = da.get_recalibration_flag(ctx.db_path)
    if needs_recal:
        st.warning(f"♻ Потребує перекалібрування ваг: {recal_reason}  (`python -m backtest.calibrate`)")

    st.subheader("Аварійна зупинка")
    if control.emergency_stop:
        st.error("🛑 Аварійна зупинка АКТИВНА: нові сигнали по всіх символах пропускаються.")
    st.caption("Зупиняє розгляд нових сигналів на наступному M15-барі; відкриті позиції не закриває (це робить EA).")
    b1, b2, b3 = st.columns([2, 2, 3])
    b1.button("🛑 АВАРІЙНА ЗУПИНКА", type="primary", disabled=control.emergency_stop,
              on_click=_cb_emergency, args=(store, True), width="stretch")
    confirm = b3.checkbox("Підтверджую зняття зупинки", key="ctl_release_confirm", disabled=not control.emergency_stop)
    b2.button("Зняти зупинку", disabled=not (control.emergency_stop and confirm),
              on_click=_cb_emergency, args=(store, False), width="stretch")

    st.subheader("Символи")
    for symbol in symbols:
        enabled, mode = control.enabled[symbol], control.mode[symbol]
        gate = da.load_gate_view(symbol, cfg, store)
        with st.container(border=True):
            head, act = st.columns([3, 2])
            head.markdown(f"### {symbol} — {'▶ увімкнено' if enabled else '⏸ вимкнено'}")
            act.button("Вимкнути символ" if enabled else "Увімкнути символ", key=f"ctl_en_{symbol}",
                       on_click=_cb_enabled, args=(store, symbol, not enabled), width="stretch")

            st.markdown("**Режим** (dry-run → live gate, п. 16)")
            st.caption({
                "dry_run": "Зараз: DRY-RUN примусово (з дашборда) — `_order.csv` не пишеться.",
                "live": "Зараз: LIVE дозволено дашбордом (фактично також залежить від прапорця --dry-run запуску main.py).",
            }.get(mode, "Зараз: не задано дашбордом — діє режим запуску main.py."))
            if gate.rows:
                for name, ok, detail in gate.rows:
                    st.markdown(f"{'✅' if ok else '❌'} `{name}`" + (f" — {detail}" if detail else ""))
            if gate.note:
                st.warning(gate.note)
            m1, m2, _ = st.columns([2, 2, 3])
            m1.button("⏸ Перемкнути в dry-run", key=f"ctl_dry_{symbol}", disabled=(mode == "dry_run"),
                      on_click=_cb_mode, args=(store, cfg, symbol, "dry_run"), width="stretch")
            m2.button("▶ Дозволити live", key=f"ctl_live_{symbol}", type="primary",
                      disabled=(mode == "live") or not gate.all_passed,
                      on_click=_cb_mode, args=(store, cfg, symbol, "live"), width="stretch",
                      help="Активна лише коли виконано всі критерії gate. Система лише знімає заборону — вмикаєш ти.")

    st.subheader("Поточні параметри (read-only)")
    st.caption(f"config_version: **{cfg.version}** · sha256: `{cfg.file_hash[:16]}…` · файл: `{cfg.source_path}`")
    for section in CONFIG_SECTIONS:
        val = cfg.get(section)
        if val is not None:
            with st.expander(section):
                st.json(val)
    overrides = {s: sc.risk_overrides for s, sc in cfg.symbols.items() if sc.risk_overrides}
    if overrides:
        with st.expander("symbols.*.risk (перекриття по символах)"):
            st.json(overrides)
    versions = da.list_config_versions(ctx.db_path)
    if not versions.empty:
        with st.expander("Історія config_versions (SQLite)"):
            st.dataframe(versions, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Точка входу
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        config = get_config()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не вдалось завантажити settings.yaml: {exc}")
        st.stop()

    with st.sidebar:
        st.title("📈 Gerchik Signal Engine")
        page = st.radio("Сторінка", PAGES, key="page")
        st.divider()
        files_default = os.environ.get("MT5_FILES_DIR") or str(config.mt5_files_dir)
        files_dir = _abs(st.text_input("MT5 Files dir", files_default, key="cfg_files_dir"))
        logs_dir = _abs(st.text_input("Директорія logs", str(config.get("paths", "logs_dir")), key="cfg_logs_dir"))
        db_path = _abs(st.text_input("SQLite state", str(config.state_db_path), key="cfg_db_path"))
        refresh = st.selectbox("Автооновлення", list(REFRESH_CHOICES), index=2, key="cfg_refresh")
        if st.button("🔄 Оновити зараз", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption(f"config_version: {config.version}")
        if not files_dir.is_dir():
            st.warning(f"Директорія не існує: {files_dir}")

    ctx = Ctx(config, files_dir, logs_dir, db_path, REFRESH_CHOICES[refresh])

    control = da.get_control_state(db_path, list(config.symbols))
    if control.emergency_stop:
        st.error("🛑 АВАРІЙНА ЗУПИНКА активна — нові сигнали не розглядаються (зняти: сторінка «Керування»).")

    st.header(page)
    if page == "Огляд":
        _run(page_overview, ctx)
    elif page == "Графік":
        _run(page_chart, ctx)
    elif page == "Журнал рішень":
        _run(page_journal, ctx, auto_refresh=False)     # автооновлення збило б розгорнутий ланцюжок
    elif page == "Ризик/PnL":
        _run(page_risk, ctx)
    else:
        _run(page_control, ctx, auto_refresh=False)     # кнопки керування — без фонового перемальовування


main()
