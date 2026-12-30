"""A file-only path to a first discrepancy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compare import compare
from .model import Snapshot
from .read import parse_json, parse_csv


def register(commands) -> None:
    parser = commands.add_parser("diff", help="Compare two order book exports without an adapter.")
    parser.add_argument("expected", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument(
        "--depth-only", action="store_true", help="Compare only price-level totals."
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit the full machine-readable report."
    )


def read(path: Path) -> Snapshot:
    try:
        parser = parse_csv if path.suffix.lower() == ".csv" else parse_json
        return parser(path.read_bytes().decode("utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def describe(report: dict) -> str:
    status = "Match" if report["matches"] else "Different"
    lines = [f"{status} across {report['levels']} price levels"]
    for name in report["missing_symbols"]:
        lines.append(f"Missing symbol {name}")
    for name in report["unexpected_symbols"]:
        lines.append(f"Unexpected symbol {name}")
    for d in report["differences"]:
        lines.append(f"{d['symbol']} {d['side'].upper()} @ {d['price']}")
        for label in ("expected", "actual"):
            side = d[label]
            orders = f", orders {side['orders']}" if "orders" in side else ""
            lines.append(f"  {label:8} {side['quantity']}{orders}")
        if "queue" in d:
            q = d["queue"]
            for what in ("missing", "unexpected"):
                if q[what]:
                    lines.append(f"  {what} orders " + ", ".join(q[what]))
            for size in q["resized"]:
                lines.append(f"  order {size['order_id']}  {size['expected']} -> {size['actual']}")
            if shift := q["first_shared_priority_change"]:
                lines.append(
                    f"  shared position {shift['position']}  "
                    f"{shift['expected']} -> {shift['actual']}"
                )
    lines.extend(
        ["Checked  " + ", ".join(report["checked"]), "Unchecked  " + ", ".join(report["unchecked"])]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    report = compare(read(args.expected), read(args.actual), depth_only=args.depth_only)
    print(json.dumps(report, indent=2) if args.json else describe(report))
    return int(not report["matches"])
