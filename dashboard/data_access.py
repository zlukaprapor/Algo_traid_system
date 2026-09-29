"""
Етап 3 — dashboard/data_access.py [Архітектурне рішення] (§8, §10 крок 13)

Шар читання для дашборда. Правило: дашборд НІЧОГО не рахує заново — лише
читає вже готові артефакти системи:
  * `{symbol}_H1.csv` / `{symbol}_M15.csv`  — ціни (читається лише хвіст файла)
  * `{symbol}_status.json`                  — стан позиції від EA
  * `logs/pipeline_{date}.jsonl`            — журнал рішень (§6)
  * `state/gerchik_state.db` (SQLite)       — рівні, ризик, order_acks, версії конфіга

Читання SQLite — окремим read-only з'єднанням (`mode=ro`), тож дашборд ніколи
не створює/не змінює БД при перегляді. Якщо файла БД чи таблиці ще немає
(перший запуск системи) — повертаються порожні результати, без винятків.

Запис (сторінка «Керування») — лише у 3 таблиці прапорців (`symbol_enabled`,
`symbol_mode`, `runtime_flags`) і лише через `StateStore` (див. `get_writer_store`
в app.py), а не сирим SQL.
"""
from __future__ import annotations

import dataclasses
import io
import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

from data.loader import EXPECTED_COLUMNS, csv_filename

BAR_TIME_FORMAT = "%Y.%m.%dT%H:%M"

# Порядок модулів у ланцюжку (як у SymbolRunner: ... -> 9.5 -> 12 -> 10). Модуль 1 —
# лише помилки завантаження/runner (окремі записи з module=1), не через PipelineLogger.
CHAIN_ORDER: list[float] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9.5, 12, 10]
MODULE_TITLES: dict[float, str] = {
    1: "data_loader / runner", 2: "level_engine", 3: "pattern_classifier", 4: "confirmation",
    5: "entry_planner", 6: "stop_engine", 7: "trade_lifecycle", 8: "probability",
    9: "trade_manager", 9.5: "portfolio_risk", 12: "session_filter", 10: "decision_engine / broker",
}

_PIPELINE_FILE_RE = re.compile(r"^pipeline_(\d{4}-\d{2}-\d{2})\.jsonl$")

# Поля верхнього рівня запису журналу (п. 6.1) + extra, які пишуть модулі 10/broker.
PIPELINE_COLUMNS = [
    "file_day", "seq", "ts", "symbol", "tf", "bar_time", "module", "module_name", "config_version",
    "checks", "result", "reason", "next_module",
    "signal_type", "direction", "rr", "ml_probability", "tau", "entry_price", "stop_loss",
    "take_profit", "accepted", "event", "ack_status", "ticket", "fill_price",
]


def fmt_module(m: Any) -> str:
    """9.0 -> '9', 9.5 -> '9.5' (у JSON module з'являється і як int, і як float)."""
    try:
        f = float(m)
    except (TypeError, ValueError):
        return str(m)
    return str(int(f)) if f == int(f) else str(f)


# ---------------------------------------------------------------------------
# CSV з цінами / status.json
# ---------------------------------------------------------------------------

def price_csv_path(files_dir: Path, symbol: str, timeframe: str) -> Path:
    return Path(files_dir) / csv_filename(symbol, timeframe)


def tail_csv(path: Path, n: int) -> pd.DataFrame:
    """Останні `n` барів CSV без читання всього файла (M15 з 2000 року — сотні
    тисяч рядків). Частково записаний рядок (EA дописує файл, п. 19.5) і рядки
    з нечисловими OHLC відкидаються. Колонка `t` — datetime бару (наївний, час
    брокера, лише для осі графіка). Немає файла / порожній / не той формат —
    порожній DataFrame."""
    empty = pd.DataFrame(columns=[*EXPECTED_COLUMNS, "t"])
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as f:
            header_line = f.readline().decode("utf-8-sig", "replace").strip()
            block, pos, data = 64 * 1024, size, b""
            while pos > 0 and data.count(b"\n") <= n + 1:
                step = min(block, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
    except OSError:
        return empty

    lines = data.decode("utf-8", "replace").splitlines()
    if pos > 0:
        lines = lines[1:]                      # перший рядок блоку міг обрізатись
    elif lines and lines[0].strip() == header_line:
        lines = lines[1:]                      # дійшли до початку файла — це заголовок
    n_cols = len(EXPECTED_COLUMNS)
    lines = [ln for ln in lines if ln.strip() and ln.count(",") == n_cols - 1][-n:]
    if not lines or header_line.split(",") != EXPECTED_COLUMNS:
        return empty

    df = pd.read_csv(io.StringIO("\n".join([header_line, *lines])), dtype=str)
    for col in EXPECTED_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["t"] = pd.to_datetime(df["datetime"], format=BAR_TIME_FORMAT, errors="coerce")
    df = df.dropna(subset=["t", "open", "high", "low", "close"]).reset_index(drop=True)
    return df if len(df) else empty


def file_mtime(path: Path) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def read_status(files_dir: Path, symbol: str) -> Optional[dict]:
    """`{symbol}_status.json` як dict; None — файла немає; `{"_parse_error": ...}` —
    файл є, але не парситься (наприклад, EA саме його переписує)."""
    path = Path(files_dir) / f"{symbol}_status.json"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"_parse_error": str(exc)}
    return data if isinstance(data, dict) else {"_parse_error": "очікувався JSON-об'єкт"}


# ---------------------------------------------------------------------------
# SQLite (read-only)
# ---------------------------------------------------------------------------

@contextmanager
def _ro_connect(db_path: Path) -> Iterator[Optional[sqlite3.Connection]]:
    p = Path(db_path)
    conn: Optional[sqlite3.Connection] = None
    if p.exists():
        try:
            conn = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error:
            conn = None
    try:
        yield conn
    finally:
        if conn is not None:
            conn.close()


def _query(db_path: Path, sql: str, params: tuple = ()) -> list[dict]:
    """SELECT → список dict. Немає БД / таблиці / помилка читання — []."""
    with _ro_connect(db_path) as conn:
        if conn is None:
            return []
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        except sqlite3.Error:
            return []


def get_active_levels(db_path: Path, symbol: str) -> pd.DataFrame:
    """Дзеркало `StateStore.get_active_levels` (той самий SELECT), але read-only."""
    rows = _query(
        db_path,
        "SELECT * FROM active_levels WHERE symbol=? AND status='active' ORDER BY price", (symbol,),
    )
    return pd.DataFrame(rows)


def list_trading_days(db_path: Path) -> list[str]:
    rows = _query(db_path, "SELECT DISTINCT trading_day FROM daily_risk_counters ORDER BY trading_day DESC")
    return [r["trading_day"] for r in rows]


def get_daily_risk(db_path: Path, trading_day: str) -> dict[str, dict]:
    rows = _query(
        db_path,
        "SELECT symbol, used_risk_pct, trades_count, updated_at FROM daily_risk_counters WHERE trading_day=?",
        (trading_day,),
    )
    return {r["symbol"]: r for r in rows}


def get_consecutive_losses(db_path: Path) -> dict[str, dict]:
    rows = _query(db_path, "SELECT symbol, count, last_trade_result, updated_at FROM consecutive_losses")
    return {r["symbol"]: r for r in rows}


def list_order_acks(db_path: Path, limit: int = 2000) -> pd.DataFrame:
    """Усі order_acks (SELECT * — якщо в схемі з'явиться, напр., `pnl`, він піде далі)."""
    rows = _query(db_path, "SELECT * FROM order_acks ORDER BY order_written_at DESC LIMIT ?", (int(limit),))
    return pd.DataFrame(rows)


def list_config_versions(db_path: Path, limit: int = 20) -> pd.DataFrame:
    rows = _query(db_path, "SELECT * FROM config_versions ORDER BY created_at DESC LIMIT ?", (int(limit),))
    return pd.DataFrame(rows)


@dataclass
class ControlState:
    emergency_stop: bool = False
    enabled: dict[str, bool] = field(default_factory=dict)
    mode: dict[str, Optional[str]] = field(default_factory=dict)   # None = не задано дашбордом


def get_control_state(db_path: Path, symbols: list[str]) -> ControlState:
    st_ = ControlState()
    flag = _query(db_path, "SELECT value FROM runtime_flags WHERE key='emergency_stop'")
    st_.emergency_stop = bool(flag) and flag[0]["value"] == "1"
    en = {r["symbol"]: bool(r["enabled"]) for r in _query(db_path, "SELECT symbol, enabled FROM symbol_enabled")}
    md = {r["symbol"]: r["mode"] for r in _query(db_path, "SELECT symbol, mode FROM symbol_mode")}
    for s in symbols:
        st_.enabled[s] = en.get(s, True)
        st_.mode[s] = md.get(s)
    return st_


def get_recalibration_flag(db_path: Path) -> tuple[bool, str]:
    """Прапорець \"потребує перекалібрування\" (Етап 4, п. 13.2): ставить
    `python -m backtest.calibrate --check-staleness`. Немає БД/ключа -> (False, \"\")."""
    rows = _query(db_path, "SELECT key, value FROM runtime_flags WHERE key IN ('recalibration_needed', 'recalibration_reason')")
    vals = {r["key"]: r["value"] for r in rows}
    return vals.get("recalibration_needed") == "1", vals.get("recalibration_reason", "")


# ---------------------------------------------------------------------------
# Журнал рішень (pipeline_*.jsonl)
# ---------------------------------------------------------------------------

def list_log_days(logs_dir: Path) -> list[str]:
    """Дні, для яких є `pipeline_{YYYY-MM-DD}.jsonl`, від новішого до старішого."""
    try:
        names = [p.name for p in Path(logs_dir).iterdir() if p.is_file()]
    except OSError:
        return []
    days = [m.group(1) for n in names if (m := _PIPELINE_FILE_RE.match(n))]
    return sorted(days, reverse=True)


def _read_jsonl(path: Path, file_day: str) -> list[dict]:
    out: list[dict] = []
    try:
        with open(path, encoding="utf-8") as f:
            for seq, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue                    # частково дописаний останній рядок
                if isinstance(rec, dict):
                    rec["file_day"], rec["seq"] = file_day, seq
                    out.append(rec)
    except OSError:
        pass
    return out


def load_pipeline(logs_dir: Path, days: list[str]) -> pd.DataFrame:
    """Записи журналу за перелічені дні в порядку запису (file_day, seq). Усі
    колонки з PIPELINE_COLUMNS гарантовано присутні (навіть для порожнього дня)."""
    records: list[dict] = []
    for day in sorted(set(days)):
        records.extend(_read_jsonl(Path(logs_dir) / f"pipeline_{day}.jsonl", day))
    df = pd.DataFrame(records)
    for col in PIPELINE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[[*PIPELINE_COLUMNS, *[c for c in df.columns if c not in PIPELINE_COLUMNS]]]


def adjacent_days(all_days: list[str], day: str) -> list[str]:
    """Обраний день + сусідні (кандидат, що чекав підтвердження, може фіналізуватись
    вже наступного дня за часом запису — тож ланцюжок шукаємо ±1 день)."""
    asc = sorted(all_days)
    if day not in asc:
        return [day]
    i = asc.index(day)
    return asc[max(0, i - 1): i + 2]


def _module_key(m: Any) -> float:
    try:
        return float(m)
    except (TypeError, ValueError):
        return -1.0


def build_chain(df: pd.DataFrame, symbol: str, bar_time: str) -> dict[float, list[dict]]:
    """Ланцюжок п. 6.2: записи з однаковим `bar_time + symbol`, згруповані за модулем
    у порядку CHAIN_ORDER (модулі без записів → порожній список — «діра» видно явно)."""
    chain: dict[float, list[dict]] = {m: [] for m in CHAIN_ORDER}
    if df.empty:
        return chain
    sub = df[(df["symbol"] == symbol) & (df["bar_time"] == bar_time)].sort_values(["file_day", "seq"])
    for rec in sub.to_dict("records"):
        key = _module_key(rec.get("module"))
        chain.setdefault(key, []).append(rec)
    return chain


def extract_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Сигнали з записів Модуля 10 (`decision_engine`): entry/SL/TP/RR/тип. Стан
    виконання додається з записів broker (`dry_run_order` / `submit_order` / `order_ack`)."""
    cols = ["symbol", "bar_time", "signal_type", "direction", "entry_price", "stop_loss",
            "take_profit", "rr", "ml_probability", "accepted", "execution", "reason", "ts"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    dec = df[(df["module_name"] == "decision_engine") & df["entry_price"].notna()].copy()
    if dec.empty:
        return pd.DataFrame(columns=cols)

    exec_state: dict[tuple[str, str], str] = {}
    brk = df[df["module_name"] == "broker"].sort_values(["file_day", "seq"])
    for rec in brk.to_dict("records"):
        key = (rec["symbol"], rec["bar_time"])
        ev = rec.get("event")
        if ev == "dry_run_order":
            exec_state[key] = "dry-run"
        elif ev == "submit_order" and rec.get("result") == "passed":
            exec_state.setdefault(key, "наказ записано")
        elif ev == "order_ack" and isinstance(rec.get("ack_status"), str):
            exec_state[key] = rec["ack_status"]
    dec["execution"] = [exec_state.get((s, b), "") for s, b in zip(dec["symbol"], dec["bar_time"])]
    dec["accepted"] = dec["accepted"].fillna(False).astype(bool)
    dec = dec.sort_values(["file_day", "seq"], ascending=False)
    return dec[cols].reset_index(drop=True)


def latest_by_module(df: pd.DataFrame, module: float) -> list[dict]:
    """Найсвіжіший запис модуля на кожен символ."""
    if df.empty:
        return []
    sub = df[df["module"].map(_module_key) == float(module)].sort_values(["file_day", "seq"])
    return list(sub.groupby("symbol").tail(1).to_dict("records"))


def check_value(record: dict, name: str) -> Any:
    for c in record.get("checks") or []:
        if isinstance(c, dict) and c.get("name") == name:
            return c.get("value")
    return None


def latest_group_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Останній запис Модуля 9.5 на кожну кореляційну групу (checks: correlation_group,
    group_risk_pct, max_group_risk_pct). Записи без групи (`n/a`) пропускаються."""
    rows: dict[str, dict] = {}
    if not df.empty:
        sub = df[df["module"].map(_module_key) == 9.5].sort_values(["file_day", "seq"])
        for rec in sub.to_dict("records"):
            group = check_value(rec, "correlation_group")
            if not group:
                continue
            rows[str(group)] = {
                "group": str(group),
                "group_risk_pct": check_value(rec, "group_risk_pct"),
                "max_group_risk_pct": check_value(rec, "max_group_risk_pct"),
                "symbol": rec["symbol"], "bar_time": rec["bar_time"], "result": rec["result"],
            }
    return pd.DataFrame(list(rows.values()))


# ---------------------------------------------------------------------------
# Dry-run -> Live gate (Етап 5) — м'яка залежність
# ---------------------------------------------------------------------------

@dataclass
class GateView:
    available: bool
    rows: list[tuple[str, bool, str]]      # (критерій, виконано, деталі)
    all_passed: bool
    note: str = ""


def _normalize_gate(status: Any) -> list[tuple[str, bool, str]]:
    """Приводить результат `decision.live_gate.check_gate_criteria()` до рядків
    (критерій, виконано, деталі). Очікується `status.criteria` (dict) або dataclass/dict
    з булевими полями; значення критерію — `bool`, `(bool, деталі)` або об'єкт з `.passed`.
    Небулеві поля (метрики) ігноруються."""
    crit = getattr(status, "criteria", None)
    if crit is None and dataclasses.is_dataclass(status) and not isinstance(status, type):
        crit = {f.name: getattr(status, f.name) for f in dataclasses.fields(status)}
    if crit is None and isinstance(status, dict):
        crit = status
    rows: list[tuple[str, bool, str]] = []
    for name, v in (crit or {}).items():
        if isinstance(v, bool):
            rows.append((str(name), v, ""))
        elif isinstance(v, (tuple, list)) and v and isinstance(v[0], bool):
            rows.append((str(name), v[0], str(v[1]) if len(v) > 1 else ""))
        elif hasattr(v, "passed"):
            rows.append((str(name), bool(v.passed), str(getattr(v, "detail", "") or "")))
    return rows


def load_gate_view(symbol: str, config: Any, store: Any) -> GateView:
    """Критерії live-gate (§16) для символу. Fail-safe: якщо `decision/live_gate.py`
    (Етап 5) ще не існує або впав/повернув щось незрозуміле — перемикач на live ЗАБЛОКОВАНО."""
    try:
        from decision import live_gate           # Етап 5 — ще може не існувати
    except ImportError:
        return GateView(False, [], False, "Етап 5 не реалізовано (decision/live_gate.py відсутній) — live заблоковано")
    try:
        rows = _normalize_gate(live_gate.check_gate_criteria(symbol, config, store))
    except Exception as exc:  # noqa: BLE001 — будь-яка помилка gate = заблоковано
        return GateView(False, [], False, f"check_gate_criteria впала: {type(exc).__name__}: {exc}")
    if not rows:
        return GateView(False, [], False, "GateStatus не містить булевих критеріїв — live заблоковано")
    return GateView(True, rows, all(ok for _, ok, _ in rows))
