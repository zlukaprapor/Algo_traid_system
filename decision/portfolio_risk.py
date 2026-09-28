"""
Модуль 9.5 — decision/portfolio_risk.py [Архітектурне рішення]

Кореляційний ліміт ризику між символами (11.9):
    group_risk = Σ R_trade_k  для всіх відкритих/pending позицій k у групі,
                 з урахуванням напрямку
    accept ⟺ group_risk ≤ portfolio_risk.max_group_risk_pct · Balance

"З урахуванням напрямку" [Інженерне рішення, ТЗ не деталізує формулу]:
трактуємо як ЗНАКОВУ суму (direction·R_trade), а не суму модулів —
різнонапрямлені позиції в межах групи частково хеджують одна одну
(EURUSD long + XAUUSD short через долар не подвоюють ризик так, як два
long), а group_risk — це модуль знакової суми. Це м'якше за "сума всіх
модулів" і підлягає каліброванню/перегляду на бектесті (п. 13.2) так
само, як інші подібні рішення в проєкті.

Персистентного реєстру відкритих позицій (з напрямком і risk_pct) ще
немає — це впаде на execution/broker.py (Модуль 10, ще не побудований
повністю), коли з'явиться реальне відстеження угод. Тут — чиста функція
розрахунку: приймає список ВЖЕ ВІДОМИХ відкритих/pending позицій
(`OpenPosition`), нічого сама не зберігає.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.symbol_configs import AppConfig


@dataclass(frozen=True)
class OpenPosition:
    symbol: str
    direction: int      # +1 long, -1 short
    risk_pct: float      # частка балансу (як R_trade з trade_manager.py)


def find_correlation_group(symbol: str, config: AppConfig) -> Optional[tuple[str, set[str]]]:
    """Повертає (назва_групи, множина_символів_групи) або None, якщо
    символ не входить у жодну кореляційну групу з конфігу."""
    groups: dict[str, list[str]] = config.get("portfolio_risk", "correlation_groups", default={})
    for name, symbols in groups.items():
        if symbol in symbols:
            return name, set(symbols)
    return None


def compute_group_risk(
    open_positions: list[OpenPosition], group_symbols: set[str],
    candidate_symbol: str, candidate_direction: int, candidate_risk_pct: float,
) -> float:
    """|Σ direction_k · risk_pct_k| по групі, включно з кандидатом, що
    розглядається (ще не відкритим)."""
    relevant = [p for p in open_positions if p.symbol in group_symbols]
    signed_sum = sum(p.direction * p.risk_pct for p in relevant)
    signed_sum += candidate_direction * candidate_risk_pct
    return abs(signed_sum)


@dataclass(frozen=True)
class PortfolioLimitCheck:
    allowed: bool
    reason: str
    group_name: Optional[str]
    group_risk_pct: float


def check_portfolio_limit(
    open_positions: list[OpenPosition], candidate_symbol: str, candidate_direction: int,
    candidate_risk_pct: float, config: AppConfig,
) -> PortfolioLimitCheck:
    found = find_correlation_group(candidate_symbol, config)
    if found is None:
        return PortfolioLimitCheck(True, "not_in_correlation_group", None, 0.0)

    group_name, group_symbols = found
    group_risk = compute_group_risk(open_positions, group_symbols, candidate_symbol, candidate_direction, candidate_risk_pct)
    max_group_risk = config.get("portfolio_risk", "max_group_risk_pct")
    if group_risk <= max_group_risk:
        return PortfolioLimitCheck(True, "ok", group_name, group_risk)
    return PortfolioLimitCheck(False, "portfolio_group_risk_exceeded", group_name, group_risk)
