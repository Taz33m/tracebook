"""A file-only path to a first discrepancy."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Iterator

from .columns import Projection, projection
from .compare import compare
from .logs import with_log
from .model import Snapshot
from .read import decode, parse_csv, parse_json
from .series import compare_frames, read_frames
from .series_trace import input_events


def register(commands) -> None:
    parser = commands.add_parser("diff", help="Compare two order book exports without an adapter.")
    parser.add_argument(
        "--frames",
        action="store_true",
        help="Compare exactly aligned indexed JSONL books. Explain the first differing checkpoint.",
    )
    parser.add_argument(
        "--input-digests",
        action="store_true",
        help="With --frames, require matching input_sha256 declarations at every checkpoint.",
    )
    parser.add_argument(
        "--input-trace",
        type=Path,
        metavar="EVENTS",
        help="With --frames, rehash normalized events against both input_sha256 declarations. "
        "Use --expect-last for an intentional prefix.",
    )
    parser.add_argument(
        "--expect-last",
        type=int,
        metavar="N",
        help="Require both --frames inputs to end at event index N to detect shared truncation.",
    )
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
    parser.add_argument(
        "expected", type=Path, help="Baseline CSV, JSON or --frames JSONL, or - for stdin."
    )
    parser.add_argument(
        "actual", type=Path, help="Candidate CSV, JSON or --frames JSONL, or - for stdin."
    )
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
        "--html",
        type=Path,
        metavar="FILE",
        help="Save a portable report in a new file, keeping text or JSON on stdout.",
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


def _projection_lines(report: dict) -> list[str]:
    lines = []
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
    return lines


def _scope_lines(report: dict) -> list[str]:
    lines = []
    if scope := report.get("scope"):
        lines.append(
            f"Best {scope['levels_per_side']} per side and symbol. "
            f"Omitted levels  expected {scope['expected_omitted_levels']}, "
            f"actual {scope['actual_omitted_levels']}"
        )
    return lines


def _difference_lines(report: dict, limit: int | None) -> list[str]:
    lines = []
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
    return lines


def describe_series(report: dict, limit: int | None = None) -> str:
    total = report["checkpoints"]
    unit = "checkpoint" if total == 1 else "checkpoints"
    changed = report["different_checkpoints"]
    status = f"Different at {changed} of" if changed else "Match across"
    lines = [f"{status} {total} {unit}"]
    if symbol := report.get("symbol"):
        lines.append(f"Requested symbol  {symbol}")
    if report["depth_only"]:
        lines.append("Price-level totals only (--depth-only)")
    lines.extend(_projection_lines(report))
    lines.extend(_scope_lines(report))
    if first := report["first_difference"]:
        matches = []
        for key in ("previous_match", "next_match"):
            if first[key] is not None:
                matches.append(f"{key.replace('_', ' ')} {first[key]}")
        context = f" ({', '.join(matches)})" if matches else ""
        lines.append(f"First observed difference at event {first['index']}{context}")
        lines.extend(_difference_lines(first["report"], limit))
    result = "matches" if report["last_matches"] else "differs"
    guard = ""
    if "expected_last_index" in report:
        guard = f" (verified --expect-last {report['expected_last_index']})"
    lines.append(f"Last checkpoint {report['last_index']} {result}{guard}")
    if inputs := report.get("input_digests"):
        if inputs["mode"] == "rehashed":
            lines.append(
                f"Input digests  Rehashed {inputs['hashed_events']} of {inputs['trace_events']} "
                "supplied events. Engine delivery unverified."
            )
        else:
            lines.append(
                "Input digests  Matched exporter declarations only. No trace was rehashed."
            )
        lines.append(f"Input prefix at event {report['last_index']}  {inputs['last_sha256']}")
    sample = report["sampling"]
    lines.append(
        f"Event states through {report['last_index']}  {sample['sampled_events']} sampled, "
        f"{sample['skipped_events']} skipped (largest skip {sample['largest_skip']})"
    )
    counts = report["checked_checkpoints"]
    lines.append("Checked checkpoints  " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    lines.append("Unchecked  " + ", ".join(report["unchecked"]))
    return "\n".join(lines)


def describe(report: dict, limit: int | None = None) -> str:
    status = "Match" if report["matches"] else "Different"
    unit = "price level" if report["levels"] == 1 else "price levels"
    lines = [f"{status} across {report['levels']} {unit}"]
    lines.extend(_projection_lines(report))
    if checkpoint := report.get("checkpoint"):
        text = ", ".join(
            f"{key} {value if value is not None else 'unknown'}"
            for key, value in checkpoint.items()
        )
        lines.append(f"Event checkpoint  {text}")
    lines.extend(_scope_lines(report))
    lines.extend(_difference_lines(report, limit))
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


def _compare_series(args, expected_map: Projection | None, actual_map: Projection | None) -> dict:
    with ExitStack() as files:
        trace = None
        if args.input_trace is not None:
            trace = files.enter_context(
                closing(input_events(args.input_trace, args.expected, args.actual))
            )

        def stream(path: Path, spec: Projection | None) -> Iterator[Snapshot]:
            source = (
                getattr(sys.stdin, "buffer", sys.stdin)
                if path == Path("-")
                else files.enter_context(path.open("rb"))
            )
            return read_frames(
                source,
                source=str(path),
                mapping=spec,
                symbol=args.symbol,
                input_digests=args.input_digests or trace is not None,
            )

        return compare_frames(
            stream(args.expected, expected_map),
            stream(args.actual, actual_map),
            depth_only=args.depth_only,
            levels_per_side=args.levels_per_side,
            expect_last=args.expect_last,
            input_digests=args.input_digests,
            input_trace=trace,
        )


def run(args: argparse.Namespace) -> int:
    if args.html == Path("-"):
        raise ValueError("--html requires a file path, stdout is reserved for text or JSON")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.levels_per_side is not None and args.levels_per_side < 1:
        raise ValueError("--levels-per-side must be a positive integer")
    if args.expected == args.actual == Path("-"):
        raise ValueError("only one book can come from stdin")
    if args.input_trace is not None and not args.frames:
        raise ValueError("--input-trace requires --frames")
    if args.input_digests and not args.frames:
        raise ValueError("--input-digests requires --frames")
    if args.expect_last is not None and not args.frames:
        raise ValueError("--expect-last requires --frames")
    if args.frames and (args.fills or args.outcomes):
        raise ValueError(
            "--frames compares books only, run --fills or --outcomes with a single book"
        )
    expected_map, actual_map = _load_map(args.expected_map), _load_map(args.actual_map)
    if args.frames:
        report = _compare_series(args, expected_map, actual_map)
        if args.symbol is not None:
            report["symbol"] = args.symbol
    else:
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
    if args.html is not None:
        from .._file_output import publish_new
        from .report.document import document

        publish_new(args.html.expanduser(), [document(report).encode("utf-8")])
    render = describe_series if args.frames else describe
    print(
        json.dumps(report, indent=2, allow_nan=False) if args.json else render(report, args.limit)
    )
    return int(not report["matches"])
