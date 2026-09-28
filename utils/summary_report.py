"""
utils/summary_report.py — щоденний агрегований звіт logs/summary_{date}.md (п. 6.3).

Читає logs/pipeline_{date}.jsonl і для кожного модуля (2..12) рахує: скільки
записів/барів пройшло (passed), скільки відхилено/пропущено і топ-3 причини
відмов (reason, за частотою). У кінці — фінальний список прийнятих наказів
(bar_time, symbol, signal_type, RR, ml_probability) — це записи Модуля 10
`decision_engine` з result=passed.

Порожній день (файлу немає / 0 записів) -> валідний звіт "0 записів", без
винятку (DoD етапу 1).

CLI:  python -m utils.summary_report --summary 2026-09-17 [--logs-dir logs]
(main.py у етапі 2 може делегувати сюди ж — окремої логіки там не буде).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TOP_REASONS = 3


def pipeline_log_path(logs_dir: Path | str, date: str) -> Path:
    return Path(logs_dir) / f"pipeline_{date}.jsonl"


def load_records(logs_dir: Path | str, date: str) -> list[dict[str, Any]]:
    """Читає pipeline_{date}.jsonl. Битий рядок пропускається (напр. обірваний
    запис при аварійному завершенні), решта звіту не страждає."""
    path = pipeline_log_path(logs_dir, date)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _module_sort_key(key: tuple[Any, str]) -> tuple[float, str]:
    return float(key[0]), key[1]


def build_summary(records: list[dict[str, Any]], date: str) -> str:
    lines: list[str] = [f"# Pipeline summary — {date}", ""]
    if not records:
        lines += ["Записів у `pipeline_{date}.jsonl` немає (0 барів, 0 угод).".replace("{date}", date), ""]
        lines += _orders_section([])
        return "\n".join(lines) + "\n"

    by_module: dict[tuple[Any, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_module[(r.get("module"), r.get("module_name", ""))].append(r)

    versions = sorted({str(r.get("config_version")) for r in records})
    lines += [f"Записів: **{len(records)}** · config_version: {', '.join(versions)}", ""]
    lines += [
        "## Проходження по модулях", "",
        "| Модуль | Назва | Записів | Passed | Rejected | Skipped | Топ-3 причини відмов |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for key in sorted(by_module, key=_module_sort_key):
        recs = by_module[key]
        counts = Counter(r.get("result") for r in recs)
        reasons = Counter(
            r["reason"] for r in recs if r.get("result") in ("rejected", "skipped") and r.get("reason")
        )
        top = "; ".join(f"{_esc(reason)} ×{n}" for reason, n in reasons.most_common(TOP_REASONS)) or "—"
        lines.append(
            f"| {key[0]} | {key[1]} | {len(recs)} | {counts.get('passed', 0)} | "
            f"{counts.get('rejected', 0)} | {counts.get('skipped', 0)} | {top} |"
        )
    lines.append("")

    accepted = [
        r for r in records
        if r.get("module") == 10 and r.get("module_name") == "decision_engine" and r.get("result") == "passed"
    ]
    lines += _orders_section(accepted)
    return "\n".join(lines) + "\n"


def _esc(text: str) -> str:
    return str(text).replace("|", "\\|")


def _orders_section(accepted: list[dict[str, Any]]) -> list[str]:
    lines = ["## Прийняті накази", ""]
    if not accepted:
        return lines + ["Прийнятих наказів немає.", ""]
    lines += [
        "| bar_time | symbol | signal_type | RR | ml_probability |",
        "|---|---|---|---:|---:|",
    ]
    for r in sorted(accepted, key=lambda r: (r.get("bar_time", ""), r.get("symbol", ""))):
        rr, prob = r.get("rr"), r.get("ml_probability")
        lines.append(
            f"| {r.get('bar_time')} | {r.get('symbol')} | {r.get('signal_type')} | "
            f"{rr:.2f} | {prob:.3f} |" if isinstance(rr, (int, float)) and isinstance(prob, (int, float))
            else f"| {r.get('bar_time')} | {r.get('symbol')} | {r.get('signal_type')} | {rr} | {prob} |"
        )
    return lines + [""]


def write_summary(logs_dir: Path | str, date: str) -> Path:
    """Генерує logs/summary_{date}.md; повертає шлях."""
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    out = logs_dir / f"summary_{date}.md"
    out.write_text(build_summary(load_records(logs_dir, date), date), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Згенерувати logs/summary_{date}.md")
    ap.add_argument("--summary", metavar="DATE", required=True, help="YYYY-MM-DD")
    ap.add_argument("--logs-dir", default="logs")
    args = ap.parse_args(argv)
    print(write_summary(args.logs_dir, args.summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
