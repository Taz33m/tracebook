"""A file-only path to a first discrepancy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .columns import Projection, projection
from .read import decode
from .compare import compare
from .logs import with_log
from .model import Snapshot
from .read import parse_json, parse_csv


def register(commands) -> None:
    parser = commands.add_parser("diff", help="Compare two order book exports without an adapter.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Show the first N changed price levels in text output. JSON keeps every level.",
    )
    parser.add_argument(
        "--levels-per-side",
        type=int,
        metavar="N",
        help="Compare the best N complete prices per symbol and side on each export.",
    )
    parser.add_argument("expected", type=Path, help="Baseline CSV or JSON, or - for stdin.")
    parser.add_argument("actual", type=Path, help="Candidate CSV or JSON, or - for stdin.")
    parser.add_argument(
        "--fills",
        nargs=2,
        metavar=("EXPECTED", "ACTUAL"),
        type=Path,
        help="Also compare two ordered JSON execution lists.",
    )
    parser.add_argument(
        "--outcomes",
        nargs=2,
        metavar=("EXPECTED", "ACTUAL"),
        type=Path,
        help="Also compare applied/rejected statuses and rejection codes in event order.",
    )
    parser.add_argument("--symbol", help="Supply or verify the symbol for single-market exports.")
    for name in ("expected", "actual"):
        parser.add_argument(
            f"--{name}-map",
            type=Path,
            metavar="JSON",
            help=f"Describe {name} export columns and native units in JSON.",
        )
    parser.add_argument(
        "--depth-only", action="store_true", help="Compare only price-level totals."
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit the full machine-readable report."
    )


def _load_map(path: Path | None) -> Projection | None:
    if path is None:
        return None
    try:
        return projection(decode(path.read_text(encoding="utf-8-sig")))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read(
    path: Path, mapping: Path | Projection | None = None, symbol: str | None = None
) -> Snapshot:
    fields = _load_map(mapping) if isinstance(mapping, Path) else mapping
    try:
        if path == Path("-"):
            data = sys.stdin.read().removeprefix("\ufeff")
            parser = parse_json if data.lstrip().startswith(("{", "[")) else parse_csv
        else:
            data = path.read_bytes().decode("utf-8-sig")
            parser = parse_csv if path.suffix.lower() == ".csv" else parse_json
        return parser(data, fields, symbol)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def describe(report: dict, limit: int | None = None) -> str:
    status = "Match" if report["matches"] else "Different"
    unit = "price level" if report["levels"] == 1 else "price levels"
    lines = [f"{status} across {report['levels']} {unit}"]
    for side, spec in report.get("projections", {}).items():
        if not set(spec) - {"fields"}:
            continue
        parts = []
        if field := spec.get("fields", {}).get("quantity"):
            parts.append(f"quantity from {field}")
        for unit in ("price_unit", "quantity_unit"):
            if unit in spec:
                parts.append(f"{unit} {spec[unit]}")
        if parts:
            lines.append(f"{side.capitalize()}  " + ", ".join(parts))
    if checkpoint := report.get("checkpoint"):
        text = ", ".join(
            f"{key} {value if value is not None else 'unknown'}"
            for key, value in checkpoint.items()
        )
        lines.append(f"Event checkpoint  {text}")
    if scope := report.get("scope"):
        lines.append(
            f"Best {scope['levels_per_side']} per side and symbol. "
            f"Omitted levels  expected {scope['expected_omitted_levels']}, "
            f"actual {scope['actual_omitted_levels']}"
        )
    if coverage := report.get("order_coverage"):
        if coverage["expected"] and coverage["actual"] and not coverage["shared_at_level"]:
            lines.append(
                "No IDs overlap at the same symbol, side and price. "
                "Check whether both exports use client IDs or engine IDs."
            )
    for name in report["missing_symbols"]:
        lines.append(f"Missing symbol {name}")
    for name in report["unexpected_symbols"]:
        lines.append(f"Unexpected symbol {name}")
    differences = report["differences"]
    for d in differences[:limit]:
        lines.append(f"{d['symbol']} {d['side'].upper()} @ {d['price']}")
        for label in ("expected", "actual"):
            side = d[label]
            orders = f", orders {side['orders']}" if "orders" in side else ""
            lines.append(f"  {label:8} {side['quantity']}{orders}")
        if "queue" in d:
            q = d["queue"]
            for what in ("missing", "unexpected"):
                if q[what]:
                    noun = "order" if len(q[what]) == 1 else "orders"
                    lines.append(f"  {what} {noun} " + ", ".join(q[what]))
            for size in q["resized"]:
                lines.append(f"  order {size['order_id']}  {size['expected']} -> {size['actual']}")
            for owner in q["reassigned"]:
                lines.append(
                    f"  order {owner['order_id']} owner "
                    f"{owner['expected']} -> {owner['actual']}"
                )
            if shift := q["first_shared_priority_change"]:
                lines.append(
                    f"  shared position {shift['position']}  "
                    f"{shift['expected']} -> {shift['actual']}"
                )
    if limit is not None and len(differences) > limit:
        lines.append(f"{len(differences)-limit} more changed levels. Use --json for all details.")
    for key, title in (("fills", "Fill"), ("outcomes", "Outcome")):
        if key not in report or not (change := report[key]["first_difference"]):
            continue
        lines.append(f"{title} {change['position']} differs")
        for side_name in ("expected", "actual"):
            data = change[side_name]
            lines.append(f"  {side_name:8} " + (json.dumps(data) if data else "absent"))
    lines.extend(
        ["Checked  " + ", ".join(report["checked"]), "Unchecked  " + ", ".join(report["unchecked"])]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.levels_per_side is not None and args.levels_per_side < 1:
        raise ValueError("--levels-per-side must be a positive integer")
    if args.expected == args.actual == Path("-"):
        raise ValueError("only one book can come from stdin")
    expected_map, actual_map = _load_map(args.expected_map), _load_map(args.actual_map)
    report = compare(
        read(args.expected, expected_map, args.symbol),
        read(args.actual, actual_map, args.symbol),
        depth_only=args.depth_only,
        levels_per_side=args.levels_per_side,
    )
    if expected_map or actual_map:
        report["projections"] = {
            name: spec.to_dict()
            for name, spec in (("expected", expected_map), ("actual", actual_map))
            if spec is not None
        }
    for kind in ("fills", "outcomes"):
        if files := getattr(args, kind):
            report = with_log(report, kind, *files, symbol=args.symbol)
    print(json.dumps(report, indent=2) if args.json else describe(report, args.limit))
    return int(not report["matches"])
