"""A file-only path to a first discrepancy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .columns import columns
from .read import decode
from .compare import compare
from .logs import with_fills
from .model import Snapshot
from .read import parse_json, parse_csv


def register(commands) -> None:
    parser = commands.add_parser("diff", help="Compare two order book exports without an adapter.")
    parser.add_argument("expected", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument(
        "--fills",
        nargs=2,
        metavar=("EXPECTED", "ACTUAL"),
        type=Path,
        help="Also compare two ordered JSON execution lists.",
    )
    for name in ("expected", "actual"):
        parser.add_argument(
            f"--{name}-map",
            type=Path,
            metavar="JSON",
            help=f"Map canonical fields to {name} export columns.",
        )
    parser.add_argument(
        "--depth-only", action="store_true", help="Compare only price-level totals."
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit the full machine-readable report."
    )


def read(path: Path, mapping: Path | None = None) -> Snapshot:
    try:
        parser = parse_csv if path.suffix.lower() == ".csv" else parse_json
        fields = columns(decode(mapping.read_text(encoding="utf-8-sig"))) if mapping else None
        return parser(path.read_bytes().decode("utf-8-sig"), fields)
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
    if "fills" in report and (change := report["fills"]["first_difference"]):
        lines.append(f"Fill {change['position']} differs")
        for side_name in ("expected", "actual"):
            data = change[side_name]
            lines.append(f"  {side_name:8} " + (json.dumps(data) if data else "absent"))
    lines.extend(
        ["Checked  " + ", ".join(report["checked"]), "Unchecked  " + ", ".join(report["unchecked"])]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    report = compare(
        read(args.expected, args.expected_map),
        read(args.actual, args.actual_map),
        depth_only=args.depth_only,
    )
    if args.fills:
        report = with_fills(report, *args.fills)
    print(json.dumps(report, indent=2) if args.json else describe(report))
    return int(not report["matches"])
