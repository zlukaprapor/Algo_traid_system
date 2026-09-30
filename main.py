"""
Етап 2 — main.py [Архітектурне рішення] (§5, §7, §15, §19.3, §19.6)

Точка входу live-системи.

    python main.py                       # усі символи; live лише де symbol_mode='live' (дашборд, після gate §16), решта — dry-run
    python main.py --force-live          # live БЕЗ gate (свідомий обхід)
    python main.py --dry-run             # без запису _order.csv (would_have_accepted у журнал)
    python main.py --symbol EURUSD       # лише один символ (дебаг)
    python main.py --dashboard           # рушій + дашборд однією командою (http://127.0.0.1:8501)
    python main.py --rebuild-levels      # ручний повний рескан Модуля 2 (§19.4), далі — звичайна робота

Директорія CSV/order/status (єдине джерело істини, §19.6), за пріоритетом:
    --files-dir  >  змінна оточення MT5_FILES_DIR  >  paths.mt5_files_dir у settings.yaml

Порядок старту навмисний (§5): конфіг -> StateStore (стан відновлюється з SQLite)
-> recover_state -> рівні -> ЛИШЕ ПОТІМ старт потоків з вотчерами.

Shutdown (SIGINT/SIGTERM): обробник лише виставляє stop_event і нічого не
перериває — поточний бар кожного воркера дообробляється до кінця (включно з
блоком write_order_csv -> ack -> лічильник), після чого потоки зупиняються, WAL
дописується, StateStore закривається.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Optional

from config.symbol_configs import DEFAULT_CONFIG_PATH, AppConfig
from execution.runner import (
    PositionBook, ReconcileWorker, RuntimeControl, SymbolRunner, SymbolWorker, recover_state,
)
from dashboard.launcher import start_dashboard, stop_dashboard
from state.store import StateStore
from utils.pipeline_log import PipelineLogger

log = logging.getLogger("gerchik.main")

SHUTDOWN_JOIN_TIMEOUT_SEC = 30.0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="main.py", description="Gerchik Signal Engine — live-цикл")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="шлях до settings.yaml")
    ap.add_argument("--files-dir", type=Path, default=None,
                    help="директорія MQL5/Files (перекриває MT5_FILES_DIR і settings.yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="не писати _order.csv, лише логувати would_have_accepted")
    ap.add_argument("--force-live", action="store_true",
                    help="УВАГА: live без gate для символів, де symbol_mode не задано на дашборді "
                         "(дефолт без цього прапорця — dry-run, §16)")
    ap.add_argument("--dashboard", action="store_true",
                    help="запустити дашборд (streamlit) разом із рушієм; зупиняється разом із ним")
    ap.add_argument("--dashboard-port", type=int, default=8501, help="порт дашборда (за замовч. 8501)")
    ap.add_argument("--dashboard-host", default="127.0.0.1",
                    help="адреса дашборда (за замовч. 127.0.0.1; 0.0.0.0 — свідомо, автентифікації немає)")
    ap.add_argument("--rebuild-levels", action="store_true",
                    help="ручний повний рескан рівнів (Модуль 2) з H1-історії перед стартом")
    ap.add_argument("--symbol", default=None, help="запустити лише один символ (напр. EURUSD)")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return ap.parse_args(argv)


def resolve_files_dir(args: argparse.Namespace, config: AppConfig) -> Path:
    if args.files_dir is not None:
        return Path(os.path.expanduser(str(args.files_dir)))
    env = os.environ.get("MT5_FILES_DIR")
    if env:
        return Path(os.path.expanduser(env))
    return config.mt5_files_dir


def _install_signal_handlers(stop_event: threading.Event) -> None:
    def _handler(signum, _frame):
        name = signal.Signals(signum).name
        if stop_event.is_set():
            log.warning("Повторний %s — зупинка вже триває", name)
            return
        log.warning("Отримано %s — graceful shutdown (поточні бари дообробляються)", name)
        stop_event.set()

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s",
    )

    # 1) Конфіг — завантажується один раз (§15)
    try:
        config = AppConfig.load(args.config)
    except Exception as exc:  # noqa: BLE001
        log.error("Не вдалось завантажити конфіг %s: %s", args.config, exc)
        return 2

    symbols = list(config.symbols)
    if args.symbol:
        if args.symbol not in config.symbols:
            log.error("Символ '%s' відсутній у конфізі: %s", args.symbol, symbols)
            return 2
        symbols = [args.symbol]

    files_dir = resolve_files_dir(args, config)
    if not files_dir.is_dir():
        log.error("Директорія MT5 Files не існує: %s (--files-dir / MT5_FILES_DIR / paths.mt5_files_dir)", files_dir)
        return 2

    # 2) Стан — ДО вотчера (§5): SQLite сам відновлює лічильники ризику, рівні, ack-и
    store = StateStore.instance(config.state_db_path)
    store.record_config_version(config.version, config.file_hash, note="startup")   # ідемпотентно
    logger = PipelineLogger(Path(config.get("paths", "logs_dir")), config.version)

    book = PositionBook()
    control = RuntimeControl(store=store)   # Етап 3: прапорці дашборда (SQLite)
    stop_event = threading.Event()

    def _start_mode(sym: str) -> str:
        if args.dry_run:
            return "DRY-RUN"
        m = store.get_symbol_mode(sym)
        if m == "live":
            return "LIVE"
        if m == "dry_run":
            return "DRY-RUN"
        return "LIVE(force)" if args.force_live else "DRY-RUN(gate не пройдено/не ввімкнено)"

    log.info(
        "Старт: config_version=%s symbols=%s files_dir=%s modes=%s",
        config.version, symbols, files_dir, {s_: _start_mode(s_) for s_ in symbols},
    )
    if args.force_live and not args.dry_run:
        log.warning("--force-live: символи без symbol_mode стартують у LIVE в обхід gate (§16)")

    # 3) Відновлення після рестарту: осиротілий _order.csv + реєстр позицій
    stats = recover_state(symbols, config, store, files_dir, book, dry_run=args.dry_run, logger=logger)
    log.info("Відновлення стану: %s", stats)

    # 4) Воркери (по одному на символ) — рівні будуються/відновлюються ДО старту вотчерів
    workers: list[SymbolWorker] = []
    for symbol in symbols:
        runner = SymbolRunner(
            symbol, config, store, logger=logger, mt5_files_dir=files_dir,
            dry_run=args.dry_run, book=book, control=control, force_live=args.force_live,
        )
        worker = SymbolWorker(runner, files_dir, stop_event, logger=logger)
        worker.bootstrap(rebuild_levels=args.rebuild_levels)
        workers.append(worker)

    reconciler = ReconcileWorker(symbols, config, store, files_dir, book, stop_event, logger=logger)

    _install_signal_handlers(stop_event)
    for w in workers:
        w.start()
    reconciler.start()
    dash_proc = None
    if args.dashboard:
        dash_proc = start_dashboard(files_dir, args.config, args.dashboard_port, args.dashboard_host)
    log.info("Усі потоки запущено. Ctrl+C / SIGTERM для зупинки.")

    # 5) Головний потік чекає на сигнал зупинки
    try:
        dash_warned = False
        while not stop_event.is_set():
            stop_event.wait(1.0)
            if dash_proc is not None and not dash_warned and dash_proc.poll() is not None:
                log.warning("Дашборд завершився (код %s) — рушій продовжує працювати без UI", dash_proc.returncode)
                dash_warned = True
    finally:
        stop_event.set()
        stop_dashboard(dash_proc)
        for t in [*workers, reconciler]:
            t.join(timeout=SHUTDOWN_JOIN_TIMEOUT_SEC)
            if t.is_alive():
                log.error("Потік %s не зупинився за %.0f с", t.name, SHUTDOWN_JOIN_TIMEOUT_SEC)
        store.close()       # дописує WAL
        log.info("Зупинено коректно.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
