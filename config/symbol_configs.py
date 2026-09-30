"""
Модуль 0 — config/

Єдина точка завантаження settings.yaml. Ніхто інший у системі не парсить
YAML напряму — усі модулі отримують параметри через AppConfig.

Синхронно з .mq5 EA (InpMaxSpreadPoints, InpMaxDecisionAgeMin,
InpMaxEntryDriftPoints, InpBrokerGMTOffsetHours) — значення тут мають
відповідати параметрам, виставленим у терміналі. Це відповідальність
оператора при деплої, config_versions (п. 15) фіксує лише версію
самого settings.yaml.
"""
from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).with_name("settings.yaml")


@dataclass(frozen=True)
class SymbolConfig:
    symbol: str
    point_size: float
    digits: int
    timeframes: tuple[str, ...]
    risk_overrides: dict[str, Any]

    def price_delta(self, points: float) -> float:
        """п. 19.1 — переведення 'пункти -> ціна' завжди через цю функцію,
        ніде інде в коді хардкодиться інакше."""
        return points * self.point_size


class AppConfig:
    """Обгортка над settings.yaml. Immutable після завантаження — якщо
    файл конфіга змінюється на диску, потрібен явний перезапуск
    reload() і новий config_version (п. 15), а не тихе підхоплення
    посеред обробки бару."""

    def __init__(self, raw: dict[str, Any], file_hash: str, source_path: Path):
        self._raw = raw
        self.file_hash = file_hash
        self.source_path = source_path
        self.version: str = raw["version"]
        self._symbols = self._build_symbol_configs(raw["symbols"])

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "AppConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(text)
        file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cfg = cls(raw, file_hash, path)
        cfg._validate()
        return cfg

    def with_overrides(self, overrides: dict[tuple[str, ...], Any], version: str | None = None) -> "AppConfig":
        """Нова незмінна копія конфіга з підміненими значеннями, напр.
        {("scoring", "weights"): {...}}. Оригінал не чіпає — використовується
        калібратором (п. 13.2), щоб перебирати ваги без запису на диск."""
        raw = copy.deepcopy(self._raw)
        for keys, value in overrides.items():
            node = raw
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = copy.deepcopy(value)
        if version is not None:
            raw["version"] = version
        cfg = AppConfig(raw, self.file_hash, self.source_path)
        cfg._validate()
        return cfg

    def _build_symbol_configs(self, symbols_raw: dict[str, Any]) -> dict[str, SymbolConfig]:
        out = {}
        for sym, sym_raw in symbols_raw.items():
            out[sym] = SymbolConfig(
                symbol=sym,
                point_size=float(sym_raw["point_size"]),
                digits=int(sym_raw["digits"]),
                timeframes=tuple(sym_raw.get("timeframes", ["H1", "M15"])),
                risk_overrides=sym_raw.get("risk", {}) or {},
            )
        return out

    def _validate(self) -> None:
        required_top = [
            "version", "paths", "broker", "watcher", "levels", "confirmation",
            "risk", "money_management", "portfolio_risk", "scoring",
            "execution", "trade_lifecycle", "symbols",
        ]
        missing = [k for k in required_top if k not in self._raw]
        if missing:
            raise ValueError(f"settings.yaml: відсутні обов'язкові секції: {missing}")
        if not self._symbols:
            raise ValueError("settings.yaml: секція 'symbols' порожня")
        for sym, sc in self._symbols.items():
            if sc.point_size <= 0:
                raise ValueError(f"{sym}: point_size має бути > 0")
            if sc.digits < 0:
                raise ValueError(f"{sym}: digits не може бути від'ємним")
        self._validate_gate()

    def _validate_gate(self) -> None:
        """п. 16: секція `gate` опційна (дефолти у decision/live_gate.py), але якщо
        задана — значення мають бути осмисленими, інакше gate міг би пропускати наосліп."""
        gate = self._raw.get("gate")
        if gate is None:
            return
        if not isinstance(gate, dict):
            raise ValueError("settings.yaml: gate має бути словником")
        for key in ("min_dryrun_days", "min_dryrun_trades"):
            if key in gate and (isinstance(gate[key], bool) or not isinstance(gate[key], int) or gate[key] < 1):
                raise ValueError(f"settings.yaml: gate.{key} має бути цілим >= 1")
        if "max_dryrun_drawdown_pct" in gate:
            v = gate["max_dryrun_drawdown_pct"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 < v <= 1):
                raise ValueError("settings.yaml: gate.max_dryrun_drawdown_pct має бути в (0, 1]")

    # --- доступ до даних ---

    @property
    def symbols(self) -> dict[str, SymbolConfig]:
        return self._symbols

    def symbol(self, symbol: str) -> SymbolConfig:
        try:
            return self._symbols[symbol]
        except KeyError:
            raise KeyError(f"Символ '{symbol}' відсутній у конфізі symbols: {list(self._symbols)}")

    def get(self, *keys: str, default: Any = None) -> Any:
        """Дістати вкладене значення, напр. cfg.get('levels', 'eps_points')."""
        node: Any = self._raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    @property
    def mt5_files_dir(self) -> Path:
        return Path(os.path.expanduser(self.get("paths", "mt5_files_dir")))

    @property
    def state_db_path(self) -> Path:
        return Path(self.get("paths", "state_db"))

    @property
    def broker_gmt_offset_hours(self) -> int:
        return int(self.get("broker", "broker_gmt_offset_hours"))

    def risk_param(self, symbol: str, key: str, default: Any = None) -> Any:
        """Значення з risk-секції з урахуванням символьного override
        (напр. XAUUSD.risk.sl_calc_pct_max перекриває глобальний risk.sl_calc_pct_max)."""
        sc = self.symbol(symbol)
        if key in sc.risk_overrides:
            return sc.risk_overrides[key]
        return self.get("risk", key, default=default)
