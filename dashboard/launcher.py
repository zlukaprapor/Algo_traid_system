"""
dashboard/launcher.py [Архітектурне рішення] — запуск дашборда з `main.py --dashboard`.

Дашборд лишається ОКРЕМИМ процесом (streamlit має власний цикл і потоки; падіння UI не має валити
торговий цикл), але керується з єдиної точки входу: `main.py` стартує його після воркерів і
зупиняє при graceful shutdown. Дашборд бачить ті самі шляхи, що й рушій:
  * MT5 Files dir  -> env MT5_FILES_DIR (враховує `--files-dir` main.py)
  * settings.yaml  -> env GERCHIK_CONFIG (враховує `--config` main.py)
  * SQLite / logs  -> з того самого settings.yaml

БЕЗПЕКА: на сторінці «Керування» є стоп-кнопка й перемикач live, автентифікації немає, тому за
замовчуванням слухаємо лише 127.0.0.1. Щоб відкрити ззовні — свідомо `--dashboard-host 0.0.0.0`
(бажано за reverse-proxy з паролем/VPN).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

log = logging.getLogger("gerchik.dashboard")

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = ROOT / "dashboard" / "app.py"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8501


def build_command(port: int = DEFAULT_PORT, host: str = DEFAULT_HOST) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        "--server.port", str(int(port)),
        "--server.address", host,
        "--server.headless", "true",                 # не відкривати браузер на сервері
        "--browser.gatherUsageStats", "false",
    ]


def build_env(files_dir: Path, config_path: Optional[Path] = None) -> dict[str, str]:
    env = dict(os.environ)
    env["MT5_FILES_DIR"] = str(files_dir)
    if config_path is not None:
        env["GERCHIK_CONFIG"] = str(Path(config_path).resolve())
    return env


def start_dashboard(
    files_dir: Path, config_path: Optional[Path] = None,
    port: int = DEFAULT_PORT, host: str = DEFAULT_HOST,
) -> Optional[subprocess.Popen]:
    """Запускає streamlit-процес. Повертає Popen або None, якщо streamlit недоступний / не стартував —
    рушій у цьому разі продовжує працювати без UI."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        log.error("--dashboard: пакет streamlit не встановлено (pip install streamlit) — дашборд не запущено")
        return None
    try:
        proc = subprocess.Popen(
            build_command(port, host), cwd=str(ROOT), env=build_env(files_dir, config_path),
        )
    except OSError as exc:
        log.error("Не вдалось запустити дашборд: %s", exc)
        return None
    if host in ("0.0.0.0", "::"):
        log.warning("Дашборд слухає ВСІ інтерфейси (%s:%d) без автентифікації — там стоп-кнопка й live-перемикач!", host, port)
    log.info("Дашборд запущено (pid=%d): http://%s:%d", proc.pid, "localhost" if host == "0.0.0.0" else host, port)
    return proc


def stop_dashboard(proc: Optional[subprocess.Popen], timeout: float = 10.0) -> None:
    """Коректно зупиняє дашборд: SIGTERM -> чекаємо -> SIGKILL. Безпечно для None / вже завершеного."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        log.warning("Дашборд не зупинився за %.0f с — kill", timeout)
        proc.kill()
        proc.wait(timeout=5)
    log.info("Дашборд зупинено.")
