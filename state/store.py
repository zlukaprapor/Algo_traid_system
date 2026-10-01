"""
Модуль 0.5 — state/store.py [Архітектурне рішення]

Персистентне сховище стану (SQLite, WAL): лічильник денного ризику,
лічильник збитків поспіль, прогрес БСУ->БПУ1->БПУ2, активні рівні,
звірка виконання наказів (order_acks), версії конфіга.

Модель паралелізму (п. 19.3):
- Одне з'єднання-writer на процес (Singleton тут), WAL-режим дозволяє
  конкурентні читання під час запису.
- Критичні секції ("перевірити ліміт -> записати ордер -> оновити
  лічильник") виконуються під BEGIN IMMEDIATE через контекстний
  менеджер transaction(), щоб виключити race між символами.
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_risk_counters (
  symbol TEXT NOT NULL,
  trading_day TEXT NOT NULL,
  used_risk_pct REAL NOT NULL DEFAULT 0,
  trades_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (symbol, trading_day)
);

CREATE TABLE IF NOT EXISTS consecutive_losses (
  symbol TEXT PRIMARY KEY,
  count INTEGER NOT NULL DEFAULT 0,
  last_trade_result TEXT,
  updated_at TEXT NOT NULL,
  last_loss_day TEXT               -- YYYY.MM.DD (час брокера) останнього збитку: стоп діє лише в цей день (11.8)
);

CREATE TABLE IF NOT EXISTS active_levels (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  symbol TEXT NOT NULL,
  price REAL NOT NULL,
  level_type TEXT NOT NULL,
  strength REAL NOT NULL,
  touches INTEGER NOT NULL DEFAULT 0,
  false_breakouts INTEGER NOT NULL DEFAULT 0,
  is_paranormal INTEGER NOT NULL DEFAULT 0,
  first_touch_time TEXT NOT NULL,
  last_touch_time TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_active_levels_symbol_status ON active_levels(symbol, status);

CREATE TABLE IF NOT EXISTS rebound_progress (
  symbol TEXT NOT NULL,
  level_id INTEGER NOT NULL REFERENCES active_levels(id),
  stage TEXT NOT NULL,
  bar_time TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (symbol, level_id)
);

CREATE TABLE IF NOT EXISTS order_acks (
  symbol TEXT NOT NULL,
  bar_time TEXT NOT NULL,
  order_written_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  ticket INTEGER,
  resolved_at TEXT,
  rr REAL,                         -- запланований RR наказу (для оцінки R виграшу)
  result TEXT,                     -- 'win' | 'loss' після закриття позиції
  pnl_r REAL,                      -- реалізований результат в R (див. pnl_source)
  pnl_source TEXT,                 -- 'ea_r' (EA дав R) | 'estimated_from_rr' (win=+rr, loss=-1)
  closed_at TEXT,
  PRIMARY KEY (symbol, bar_time)
);

CREATE TABLE IF NOT EXISTS config_versions (
  version TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  file_hash TEXT NOT NULL,
  note TEXT
);

-- Етап 3 (дашборд, п. 8): прапорці керування. Дашборд (окремий процес) лише
-- пише сюди, runner на кожному M15-барі читає (див. RuntimeControl).
CREATE TABLE IF NOT EXISTS symbol_enabled (
  symbol TEXT PRIMARY KEY,
  enabled INTEGER NOT NULL DEFAULT 1,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS symbol_mode (   -- 'dry_run' | 'live'; немає рядка = діє режим запуску main.py
  symbol TEXT PRIMARY KEY,
  mode TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_flags (  -- напр. emergency_stop = '1'
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- Етап 5 (live gate, п. 16). started_at = час першого запуску dry-run по символу
-- (INSERT OR IGNORE — не перезаписується). dryrun_trades — кожна угода, що пройшла
-- ВЕСЬ пайплайн у dry-run (DecisionEngine.accepted); status 'open' -> 'closed' коли
-- симулятор (backtest.engine.simulate_trade_outcome) знаходить SL/TP/time_stop.
CREATE TABLE IF NOT EXISTS symbol_dryrun_state (
  symbol TEXT PRIMARY KEY,
  started_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dryrun_trades (
  symbol TEXT NOT NULL,
  bar_time TEXT NOT NULL,            -- bar_time сигналу (як в order_acks / pipeline-журналі)
  decided_bar_time TEXT NOT NULL,    -- останній M15-бар на момент рішення: симуляція стартує ПІСЛЯ нього
  direction INTEGER NOT NULL,
  signal_type TEXT NOT NULL,
  entry_price REAL NOT NULL,
  stop_loss REAL NOT NULL,
  take_profit REAL NOT NULL,
  rr REAL NOT NULL,
  risk_pct REAL NOT NULL,            -- частка еквіті, яку ризикує угода (для еквіті-кривої)
  ml_probability REAL NOT NULL,
  tau REAL NOT NULL,
  recorded_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  exit_bar_time TEXT,
  exit_price REAL,
  exit_reason TEXT,
  pnl_r REAL,
  closed_at TEXT,
  PRIMARY KEY (symbol, bar_time)
);
CREATE INDEX IF NOT EXISTS idx_dryrun_trades_symbol_status ON dryrun_trades(symbol, status);
"""

EMERGENCY_STOP_FLAG = "emergency_stop"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StateStore:
    """Singleton в межах процесу — див. п. 19.3. Не інстанціюйте напряму
    з кількох потоків; беріть store через StateStore.instance()."""

    _instance: Optional["StateStore"] = None
    _instance_lock = threading.Lock()

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._write_lock = threading.RLock()
        self._init_pragmas_and_schema()

    @classmethod
    def instance(cls, db_path: Path | str | None = None) -> "StateStore":
        with cls._instance_lock:
            if cls._instance is None:
                if db_path is None:
                    raise ValueError("Перший виклик instance() потребує db_path")
                cls._instance = cls(db_path)
            return cls._instance

    @classmethod
    def reset_instance_for_tests(cls) -> None:
        """Лише для тестів: скидає Singleton між тест-кейсами."""
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance._conn.close()
            cls._instance = None

    def _init_pragmas_and_schema(self) -> None:
        with self._write_lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA)
            self._migrate()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """BEGIN IMMEDIATE навколо критичної секції (п. 19.3) — серіалізує
        конкурентні перевірка-ліміту+запис між символами через єдиний
        writer-конекшн."""
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    @contextmanager
    def critical_section(self) -> Iterator[None]:
        """Міжсимвольний м'ютекс для блоку \"перевірити ліміт -> записати ордер ->
        оновити лічильник\" (п. 19.3). Той самий RLock, що й у transaction(), тож
        вкладені виклики store.add_daily_risk()/record_order_written() (кожен зі
        своїм BEGIN IMMEDIATE) не блокуються, а от два символи одночасно цей
        блок пройти не можуть."""
        with self._write_lock:
            yield

    # ---------------- daily_risk_counters ----------------

    def get_daily_risk(self, symbol: str, trading_day: str) -> tuple[float, int]:
        row = self._conn.execute(
            "SELECT used_risk_pct, trades_count FROM daily_risk_counters "
            "WHERE symbol=? AND trading_day=?",
            (symbol, trading_day),
        ).fetchone()
        if row is None:
            return 0.0, 0
        return row["used_risk_pct"], row["trades_count"]

    def add_daily_risk(self, symbol: str, trading_day: str, risk_pct_delta: float) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO daily_risk_counters (symbol, trading_day, used_risk_pct, trades_count, updated_at)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(symbol, trading_day) DO UPDATE SET
                    used_risk_pct = used_risk_pct + excluded.used_risk_pct,
                    trades_count = trades_count + 1,
                    updated_at = excluded.updated_at
                """,
                (symbol, trading_day, risk_pct_delta, _utcnow_iso()),
            )

    # ---------------- consecutive_losses ----------------

    def _migrate(self) -> None:
        """Легкі міграції для БД, створених старішими версіями (CREATE IF NOT EXISTS колонок не додає)."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(consecutive_losses)").fetchall()}
        if "last_loss_day" not in cols:
            self._conn.execute("ALTER TABLE consecutive_losses ADD COLUMN last_loss_day TEXT")
        ack_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(order_acks)").fetchall()}
        for name, decl in (("rr", "REAL"), ("result", "TEXT"), ("pnl_r", "REAL"),
                           ("pnl_source", "TEXT"), ("closed_at", "TEXT")):
            if name not in ack_cols:
                self._conn.execute(f"ALTER TABLE order_acks ADD COLUMN {name} {decl}")

    def get_loss_streak(self, symbol: str) -> tuple[int, Optional[str]]:
        """(збитків поспіль, день останнього збитку YYYY.MM.DD | None)."""
        row = self._conn.execute(
            "SELECT count, last_loss_day FROM consecutive_losses WHERE symbol=?", (symbol,)
        ).fetchone()
        return (row["count"], row["last_loss_day"]) if row else (0, None)

    def reset_consecutive_losses(self, symbol: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE consecutive_losses SET count=0, last_loss_day=NULL, updated_at=? WHERE symbol=?",
                (_utcnow_iso(), symbol),
            )

    def get_dryrun_daily(self, symbol: str, trading_day: str) -> tuple[float, int]:
        """(сума risk_pct, кількість) dry-run угод із сигналом у цей торговий день — дзеркало
        daily_risk_counters для dry-run (спільні live-лічильники dry-run НЕ чіпає)."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(risk_pct), 0) AS r, COUNT(*) AS n FROM dryrun_trades "
            "WHERE symbol=? AND substr(bar_time, 1, 10)=?", (symbol, trading_day),
        ).fetchone()
        return float(row["r"]), int(row["n"])

    def get_dryrun_loss_streak(self, symbol: str) -> tuple[int, Optional[str]]:
        """Збитки поспіль серед ЗАКРИТИХ dry-run угод (pnl_r <= 0 = збиток, як у live
        `_result_from_status`) і день останнього збитку (за exit_bar_time)."""
        rows = self._conn.execute(
            "SELECT pnl_r, exit_bar_time FROM dryrun_trades WHERE symbol=? AND status='closed' "
            "ORDER BY exit_bar_time DESC, bar_time DESC", (symbol,),
        ).fetchall()
        count, last_day = 0, None
        for r in rows:
            if r["pnl_r"] is not None and r["pnl_r"] <= 0:
                count += 1
                last_day = last_day or (r["exit_bar_time"] or "")[:10] or None
            else:
                break
        return count, last_day

    def get_consecutive_losses(self, symbol: str) -> int:
        row = self._conn.execute(
            "SELECT count FROM consecutive_losses WHERE symbol=?", (symbol,)
        ).fetchone()
        return row["count"] if row else 0

    def record_trade_result(self, symbol: str, result: str, trading_day: Optional[str] = None) -> int:
        """result: 'win' | 'loss'. Повертає новий лічильник поспіль-збитків.
        `trading_day` (YYYY.MM.DD, час брокера) — день збитку; за ним стоп 11.8 знімається наступного дня."""
        if result not in ("win", "loss"):
            raise ValueError("result має бути 'win' або 'loss'")
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT count, last_loss_day FROM consecutive_losses WHERE symbol=?", (symbol,)
            ).fetchone()
            new_count = (row["count"] + 1) if (result == "loss" and row) else (1 if result == "loss" else 0)
            if result == "loss":
                loss_day = trading_day or (row["last_loss_day"] if row else None)
            else:
                loss_day = None
            conn.execute(
                """
                INSERT INTO consecutive_losses (symbol, count, last_trade_result, updated_at, last_loss_day)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    count = excluded.count,
                    last_trade_result = excluded.last_trade_result,
                    updated_at = excluded.updated_at,
                    last_loss_day = excluded.last_loss_day
                """,
                (symbol, new_count, result, _utcnow_iso(), loss_day),
            )
            return new_count

    # ---------------- active_levels ----------------

    def insert_level(
        self, symbol: str, price: float, level_type: str, strength: float,
        touches: int, false_breakouts: int, is_paranormal: bool,
        first_touch_time: str, last_touch_time: str,
    ) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO active_levels
                (symbol, price, level_type, strength, touches, false_breakouts,
                 is_paranormal, first_touch_time, last_touch_time, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (symbol, price, level_type, strength, touches, false_breakouts,
                 int(is_paranormal), first_touch_time, last_touch_time, _utcnow_iso()),
            )
            return cur.lastrowid

    def get_active_levels(self, symbol: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM active_levels WHERE symbol=? AND status='active' ORDER BY price",
            (symbol,),
        ).fetchall()

    def update_level_touch(
        self, level_id: int, touches_delta: int, false_breakouts_delta: int,
        strength: float, last_touch_time: str,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE active_levels SET
                    touches = touches + ?,
                    false_breakouts = false_breakouts + ?,
                    strength = ?,
                    last_touch_time = ?
                WHERE id = ?
                """,
                (touches_delta, false_breakouts_delta, strength, last_touch_time, level_id),
            )

    def archive_stale_levels(self, symbol: str, cutoff_iso: str) -> int:
        """Пруннінг (п. 17/18) — деактивує рівні без дотиків довше max_age_days."""
        with self.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE active_levels SET status='archived'
                WHERE symbol=? AND status='active' AND last_touch_time < ?
                """,
                (symbol, cutoff_iso),
            )
            return cur.rowcount

    def archive_levels_by_ids(self, ids: list[int]) -> int:
        """Архівує конкретні рівні (refresh_levels: рівні, що опинились задалеко від ціни)."""
        if not ids:
            return 0
        with self.transaction() as conn:
            placeholders = ",".join("?" * len(ids))
            cur = conn.execute(
                f"UPDATE active_levels SET status='archived' WHERE status='active' AND id IN ({placeholders})",
                list(ids),
            )
            return cur.rowcount

    def archive_all_levels(self, symbol: str) -> int:
        """Ручний повний рескан (--rebuild-levels, п. 19.4): деактивує всі
        поточні рівні символу перед build_levels_offline()."""
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE active_levels SET status='archived' WHERE symbol=? AND status='active'",
                (symbol,),
            )
            return cur.rowcount

    def trim_excess_active_levels(self, symbol: str, max_count: int) -> int:
        """Пруннінг за лімітом кількості (п. 11.1.4): якщо активних рівнів
        більше max_active_levels_per_symbol — архівує найслабші за σ(L)
        понад ліміт."""
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT id FROM active_levels
                WHERE symbol=? AND status='active'
                ORDER BY strength DESC, last_touch_time DESC
                """,
                (symbol,),
            ).fetchall()
            excess_ids = [r["id"] for r in rows[max_count:]]
            if not excess_ids:
                return 0
            placeholders = ",".join("?" * len(excess_ids))
            conn.execute(
                f"UPDATE active_levels SET status='archived' WHERE id IN ({placeholders})",
                excess_ids,
            )
            return len(excess_ids)

    # ---------------- rebound_progress ----------------

    def set_rebound_stage(self, symbol: str, level_id: int, stage: str, bar_time: str) -> None:
        if stage not in ("BSU", "BPU1", "BPU2"):
            raise ValueError("stage має бути BSU/BPU1/BPU2")
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO rebound_progress (symbol, level_id, stage, bar_time, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, level_id) DO UPDATE SET
                    stage=excluded.stage, bar_time=excluded.bar_time, updated_at=excluded.updated_at
                """,
                (symbol, level_id, stage, bar_time, _utcnow_iso()),
            )

    def get_rebound_stage(self, symbol: str, level_id: int) -> Optional[str]:
        row = self._conn.execute(
            "SELECT stage FROM rebound_progress WHERE symbol=? AND level_id=?",
            (symbol, level_id),
        ).fetchone()
        return row["stage"] if row else None

    # ---------------- order_acks (п. 4.1) ----------------

    def record_order_written(self, symbol: str, bar_time: str, rr: Optional[float] = None) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO order_acks (symbol, bar_time, order_written_at, status, rr)
                VALUES (?, ?, ?, 'pending', ?)
                ON CONFLICT(symbol, bar_time) DO NOTHING
                """,
                (symbol, bar_time, _utcnow_iso(), rr),
            )

    def record_trade_close(
        self, symbol: str, result: str, pnl_r: Optional[float], source: Optional[str],
    ) -> Optional[str]:
        """Записує результат у НАЙНОВІШИЙ виконаний ack символу, що ще не має результату.
        Повертає його bar_time (або None, якщо такого ack немає). Ідемпотентно: закритий ack не чіпається."""
        if result not in ("win", "loss"):
            raise ValueError("result має бути 'win' або 'loss'")
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT bar_time FROM order_acks WHERE symbol=? AND status='executed' AND result IS NULL "
                "ORDER BY order_written_at DESC LIMIT 1", (symbol,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE order_acks SET result=?, pnl_r=?, pnl_source=?, closed_at=? WHERE symbol=? AND bar_time=?",
                (result, pnl_r, source, _utcnow_iso(), symbol, row["bar_time"]),
            )
            return row["bar_time"]

    def list_realized_r(self, symbol: Optional[str] = None, limit: int = 1000) -> list[float]:
        """Реалізовані R живих угод (від найновіших до найстаріших -> повертаємо в хронологічному порядку)."""
        q = "SELECT pnl_r FROM order_acks WHERE pnl_r IS NOT NULL"
        args: list = []
        if symbol:
            q += " AND symbol=?"
            args.append(symbol)
        q += " ORDER BY closed_at DESC LIMIT ?"
        args.append(int(limit))
        return [float(r["pnl_r"]) for r in reversed(self._conn.execute(q, args).fetchall())]

    def resolve_order_ack(self, symbol: str, bar_time: str, status: str, ticket: int | None = None) -> None:
        if status not in ("executed", "presumed_rejected_by_ea"):
            raise ValueError("status має бути executed/presumed_rejected_by_ea")
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE order_acks SET status=?, ticket=?, resolved_at=?
                WHERE symbol=? AND bar_time=?
                """,
                (status, ticket, _utcnow_iso(), symbol, bar_time),
            )

    def get_order_ack(self, symbol: str, bar_time: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM order_acks WHERE symbol=? AND bar_time=?", (symbol, bar_time)
        ).fetchone()

    def get_latest_executed_ack(self, symbol: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM order_acks WHERE symbol=? AND status='executed' "
            "ORDER BY order_written_at DESC LIMIT 1", (symbol,),
        ).fetchone()

    def get_pending_order_acks(self, symbol: str | None = None) -> list[sqlite3.Row]:
        if symbol:
            return self._conn.execute(
                "SELECT * FROM order_acks WHERE status='pending' AND symbol=?", (symbol,)
            ).fetchall()
        return self._conn.execute("SELECT * FROM order_acks WHERE status='pending'").fetchall()

    # ---------------- config_versions (п. 15) ----------------

    def record_config_version(self, version: str, file_hash: str, note: str = "") -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO config_versions (version, created_at, file_hash, note)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(version) DO NOTHING
                """,
                (version, _utcnow_iso(), file_hash, note),
            )

    def list_config_versions(self) -> list[sqlite3.Row]:
        return self._conn.execute("SELECT * FROM config_versions ORDER BY created_at, version").fetchall()

    def count_executed_acks_since(self, since_iso: Optional[str]) -> int:
        """Скільки наказів отримали статус 'executed' після since_iso (UTC ISO).
        Використовується калібратором для каденсу 'кожні N угод' (п. 13.2)."""
        if since_iso:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM order_acks WHERE status='executed' AND resolved_at > ?", (since_iso,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM order_acks WHERE status='executed'").fetchone()
        return int(row["n"])

    # ---------------- керування з дашборда (Етап 3, п. 8) ----------------

    def set_symbol_enabled(self, symbol: str, enabled: bool) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO symbol_enabled (symbol, enabled, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET enabled=excluded.enabled, updated_at=excluded.updated_at
                """,
                (symbol, int(enabled), _utcnow_iso()),
            )

    def is_symbol_enabled(self, symbol: str) -> bool:
        """Немає рядка = символ увімкнений (дефолт до першого дотику дашборда)."""
        row = self._conn.execute(
            "SELECT enabled FROM symbol_enabled WHERE symbol=?", (symbol,)
        ).fetchone()
        return True if row is None else bool(row["enabled"])

    def set_symbol_mode(self, symbol: str, mode: str) -> None:
        if mode not in ("dry_run", "live"):
            raise ValueError("mode має бути 'dry_run' або 'live'")
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO symbol_mode (symbol, mode, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET mode=excluded.mode, updated_at=excluded.updated_at
                """,
                (symbol, mode, _utcnow_iso()),
            )

    def get_symbol_mode(self, symbol: str) -> Optional[str]:
        row = self._conn.execute("SELECT mode FROM symbol_mode WHERE symbol=?", (symbol,)).fetchone()
        return row["mode"] if row else None

    def set_runtime_flag(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO runtime_flags (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, _utcnow_iso()),
            )

    def get_runtime_flag(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._conn.execute("SELECT value FROM runtime_flags WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    # ---------------- dry-run gate (Етап 5, п. 16) ----------------

    def mark_dryrun_started(self, symbol: str, started_at_iso: Optional[str] = None) -> bool:
        """Фіксує час першого запуску dry-run по символу. Ідемпотентно: повторний виклик
        нічого не міняє (лічильник днів не скидається). True — якщо запис створено щойно."""
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO symbol_dryrun_state (symbol, started_at) VALUES (?, ?)",
                (symbol, started_at_iso or _utcnow_iso()),
            )
            return cur.rowcount == 1

    def get_dryrun_started_at(self, symbol: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT started_at FROM symbol_dryrun_state WHERE symbol=?", (symbol,)
        ).fetchone()
        return row["started_at"] if row else None

    def record_dryrun_trade(
        self, symbol: str, bar_time: str, decided_bar_time: str, direction: int, signal_type: str,
        entry_price: float, stop_loss: float, take_profit: float, rr: float, risk_pct: float,
        ml_probability: float, tau: float,
    ) -> bool:
        """Угода, що пройшла повний пайплайн у dry-run. Ідемпотентно по (symbol, bar_time)."""
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO dryrun_trades
                (symbol, bar_time, decided_bar_time, direction, signal_type, entry_price, stop_loss,
                 take_profit, rr, risk_pct, ml_probability, tau, recorded_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')
                ON CONFLICT(symbol, bar_time) DO NOTHING
                """,
                (symbol, bar_time, decided_bar_time, direction, signal_type, entry_price, stop_loss,
                 take_profit, rr, risk_pct, ml_probability, tau, _utcnow_iso()),
            )
            return cur.rowcount == 1

    def get_open_dryrun_trades(self, symbol: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM dryrun_trades WHERE symbol=? AND status='open' ORDER BY bar_time", (symbol,)
        ).fetchall()

    def close_dryrun_trade(
        self, symbol: str, bar_time: str, exit_bar_time: str, exit_price: float,
        exit_reason: str, pnl_r: float,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE dryrun_trades SET status='closed', exit_bar_time=?, exit_price=?,
                    exit_reason=?, pnl_r=?, closed_at=?
                WHERE symbol=? AND bar_time=? AND status='open'
                """,
                (exit_bar_time, exit_price, exit_reason, pnl_r, _utcnow_iso(), symbol, bar_time),
            )

    def list_closed_dryrun_trades(self, symbol: str) -> list[sqlite3.Row]:
        """Закриті dry-run угоди в порядку закриття (для еквіті-кривої)."""
        return self._conn.execute(
            "SELECT * FROM dryrun_trades WHERE symbol=? AND status='closed' "
            "ORDER BY exit_bar_time, bar_time", (symbol,),
        ).fetchall()

    def count_dryrun_trades(self, symbol: str) -> int:
        """Усі угоди, що пройшли повний пайплайн у dry-run (відкриті + закриті)."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM dryrun_trades WHERE symbol=?", (symbol,)
        ).fetchone()
        return int(row["n"])

    def close(self) -> None:
        """Graceful shutdown: дописує WAL у основний файл і закриває з'єднання."""
        with self._write_lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            self._conn.close()
