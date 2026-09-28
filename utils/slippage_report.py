"""
utils/slippage_report.py — щоденний звіт план-vs-факт logs/slippage_{date}.md (п. 6.4).

Джерела (усе — з pipeline_{date}.jsonl, записи Модуля 10 `broker`):
  * `event: submit_order`  -> entry_price/direction ордера;
  * `event: order_ack`     -> статус звірки (`executed` / `presumed_rejected_by_ea`),
                              і `fill_price`, ЯКЩО EA його передав.

ВАЖЛИВО (відкрите питання з ТЗ-продовження, етап 1 п. 4): поточний контракт EA
(`_status.json`: symbol/position_open/ticket/opened_at/updated_at) ціни
виконання НЕ містить. Тому:
  1. Якщо в `_status.json` з'явиться поле `open_price`, `reconcile_pending_acks`
     підхопить його як `fill_price`, і звіт порахує слідж ЦИФРОЮ (у пунктах,
     знак: + = гірше за плановий entry для напрямку угоди).
  2. Доки поля немає — слідж по виконаних ордерах у звіті `n/a`, а
     "впирання в поріг дрейфу" оцінюється ПРОКСІ: для кожного ордера
     |close M15-бару сигналу − entry_price| у пунктах порівнюється з
     `execution.max_entry_drift_points` (дзеркало InpMaxEntryDriftPoints).
     Це оцінка, а не факт: EA міряє дрейф від живої ціни в момент читання
     файлу, якої в логах немає. Пропозиція для .mq5 — додати `open_price` і
     `last_reject_reason` у `_status.json` (тоді проксі стане не потрібним).

Порожній день (0 угод) -> валідний звіт, без винятку.

CLI:  python -m utils.slippage_report --date 2026-09-17 [--logs-dir logs]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from config.symbol_configs import AppConfig, DEFAULT_CONFIG_PATH
from data.loader import Bar
from utils.summary_report import load_records

DEFAULT_MAX_DRIFT_POINTS = 150


def _drift_points(entry_price: float, ref_price: float, point_size: float) -> float:
    return abs(ref_price - entry_price) / point_size


def build_slippage_report(
    records: list[dict[str, Any]], date: str, config: AppConfig,
    m15_bars_by_symbol: Optional[dict[str, list[Bar]]] = None,
) -> str:
    max_drift = config.get("execution", "max_entry_drift_points", default=DEFAULT_MAX_DRIFT_POINTS)
    lines: list[str] = [f"# Slippage report — {date}", ""]

    submits: dict[tuple[str, str], dict[str, Any]] = {}
    acks: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        if r.get("module") != 10 or r.get("module_name") != "broker":
            continue
        key = (r["symbol"], r["bar_time"])
        if r.get("event") == "submit_order" and r.get("result") == "passed":
            submits[key] = r
        elif r.get("event") == "order_ack":
            acks[key] = r

    if not submits:
        lines += ["Ордерів за день немає (0 угод).", ""]
        return "\n".join(lines) + "\n"

    close_by_time: dict[str, dict[str, float]] = {}
    for sym, bars in (m15_bars_by_symbol or {}).items():
        close_by_time[sym] = {b.bar_time_raw: b.close for b in bars}

    per_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (symbol, bar_time), sub in submits.items():
        ack = acks.get((symbol, bar_time))
        status = ack["ack_status"] if ack else "pending"
        point = config.symbol(symbol).point_size
        entry = sub["entry_price"]
        fill = ack.get("fill_price") if ack else None
        slip_pts: Optional[float] = None
        if fill is not None:
            slip_pts = (fill - entry) * sub["direction"] / point   # + = гірше для напрямку угоди
        proxy_close = close_by_time.get(symbol, {}).get(bar_time)
        proxy_drift = _drift_points(entry, proxy_close, point) if proxy_close is not None else None
        per_symbol[symbol].append({
            "bar_time": bar_time, "status": status, "entry": entry, "fill": fill,
            "slip_pts": slip_pts, "proxy_drift": proxy_drift,
        })

    lines += [
        f"Поріг дрейфу EA (`execution.max_entry_drift_points`): **{max_drift}** пунктів.", "",
        "## Зведення по символах", "",
        "| Symbol | Ордерів | executed | presumed_rejected_by_ea | pending | Слідж (сер./макс, пунктів) | "
        "Проксі-дрейф ≥ порога: всього / серед rejected |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for symbol in sorted(per_symbol):
        rows = per_symbol[symbol]
        n_exec = sum(r["status"] == "executed" for r in rows)
        n_rej = sum(r["status"] == "presumed_rejected_by_ea" for r in rows)
        n_pend = sum(r["status"] == "pending" for r in rows)
        slips = [r["slip_pts"] for r in rows if r["slip_pts"] is not None]
        slip_txt = f"{sum(slips) / len(slips):.1f} / {max(slips):.1f}" if slips else "n/a (EA не передає ціну виконання)"
        with_proxy = [r for r in rows if r["proxy_drift"] is not None]
        if with_proxy:
            over = [r for r in with_proxy if r["proxy_drift"] >= max_drift]
            over_rej = [r for r in over if r["status"] == "presumed_rejected_by_ea"]
            drift_txt = f"{len(over)}/{len(with_proxy)} / {len(over_rej)}"
        else:
            drift_txt = "n/a (немає M15-барів)"
        lines.append(f"| {symbol} | {len(rows)} | {n_exec} | {n_rej} | {n_pend} | {slip_txt} | {drift_txt} |")

    lines += ["", "## Ордери", "",
              "| Symbol | bar_time | Статус | entry | fill | Слідж, пунктів | Проксі-дрейф, пунктів |",
              "|---|---|---|---:|---:|---:|---:|"]
    for symbol in sorted(per_symbol):
        for r in sorted(per_symbol[symbol], key=lambda x: x["bar_time"]):
            fill_txt = "n/a" if r["fill"] is None else str(r["fill"])
            slip_txt = "n/a" if r["slip_pts"] is None else "%.1f" % r["slip_pts"]
            drift_txt = "n/a" if r["proxy_drift"] is None else "%.1f" % r["proxy_drift"]
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s |"
                % (symbol, r["bar_time"], r["status"], r["entry"], fill_txt, slip_txt, drift_txt)
            )
    lines += ["", "> Проксі-дрейф = |close M15-бару сигналу − entry_price|; це оцінка, не факт "
                  "(див. docstring модуля).", ""]
    return "\n".join(lines) + "\n"


def write_slippage_report(
    logs_dir: Path | str, date: str, config: AppConfig,
    m15_bars_by_symbol: Optional[dict[str, list[Bar]]] = None,
) -> Path:
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    out = logs_dir / f"slippage_{date}.md"
    out.write_text(
        build_slippage_report(load_records(logs_dir, date), date, config, m15_bars_by_symbol), encoding="utf-8",
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Згенерувати logs/slippage_{date}.md")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = ap.parse_args(argv)
    print(write_slippage_report(args.logs_dir, args.date, AppConfig.load(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
