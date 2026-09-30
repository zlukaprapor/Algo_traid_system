"""Єдина точка входу: `main.py --dashboard` (dashboard/launcher.py)."""
from __future__ import annotations

import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

import main as main_mod
from dashboard import launcher

ROOT = Path(__file__).resolve().parent.parent


def test_command_is_local_headless_by_default():
    cmd = launcher.build_command()
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"] and cmd[4].endswith("dashboard/app.py")
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"          # без автентифікації — лише localhost
    assert cmd[cmd.index("--server.headless") + 1] == "true"
    assert launcher.build_command(9000, "0.0.0.0")[cmd.index("--server.port") + 1] == "9000"


def test_env_passes_files_dir_and_config(tmp_path):
    env = launcher.build_env(tmp_path, tmp_path / "s.yaml")
    assert env["MT5_FILES_DIR"] == str(tmp_path) and env["GERCHIK_CONFIG"] == str((tmp_path / "s.yaml").resolve())


def test_stop_dashboard_is_safe_for_none_and_terminates_process():
    launcher.stop_dashboard(None)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    launcher.stop_dashboard(proc, timeout=5)
    assert proc.poll() is not None
    launcher.stop_dashboard(proc)                                          # повторно — без винятків


def test_stop_dashboard_kills_process_that_ignores_sigterm():
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"                       # обробник SIGTERM уже встановлено
    launcher.stop_dashboard(proc, timeout=1)
    assert proc.poll() is not None


def test_dashboard_flags_are_parsed():
    a = main_mod.parse_args(["--dashboard", "--dashboard-port", "9001"])
    assert a.dashboard and a.dashboard_port == 9001 and a.dashboard_host == "127.0.0.1"
    assert main_mod.parse_args([]).dashboard is False                       # дашборд — opt-in


def test_main_with_dashboard_starts_and_stops_both(tmp_path):
    """Справжній запуск: main.py --dashboard --dry-run піднімає рушій і streamlit, health=ok, SIGINT гасить обох."""
    pytest.importorskip("streamlit")
    cfg = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    cfg = re.sub(r'state_db: ".*"', f'state_db: "{tmp_path}/state.db"', cfg)
    cfg = re.sub(r'logs_dir: ".*"', f'logs_dir: "{tmp_path}/logs"', cfg)
    (tmp_path / "settings.yaml").write_text(cfg, encoding="utf-8")
    files = tmp_path / "files"
    files.mkdir()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--dashboard", "--dashboard-port", str(port), "--dry-run",
         "--config", str(tmp_path / "settings.yaml"), "--files-dir", str(files)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    healthy = False
    try:
        for _ in range(80):
            if proc.poll() is not None:
                break
            try:
                healthy = urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1).read().strip() == b"ok"
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
                continue
            if healthy:
                break
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            out, _ = proc.communicate(timeout=40)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    assert healthy, out
    assert proc.returncode == 0, out
    assert "Дашборд зупинено" in out and "Зупинено коректно" in out, out
    with pytest.raises(Exception):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)   # порт закрито
