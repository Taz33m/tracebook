"""Native state checks use recorded facts and do not start an adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .._file_output import publish_new
from ._state import check_order_state


def register(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "check-state", help="Check native order statuses, fills and resting quantities."
    )
    parser.add_argument("source", help="Order-state JSONL file, or - for stdin.")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report.")
    parser.add_argument("--output", type=Path, help="Save JSON to a new file.")


def describe(report: dict) -> str:
    bad = report["inconsistent_observations"]
    noun = "order" if report["orders"] == 1 else "orders"
    lines = [
        f"{bad}/{report['observations']} inconsistent observations"
        f" across {report['orders']} {noun}."
    ]
    for row in report["examples"]:
        resting = "absent" if row["resting"] is None else row["resting"]
        where = f"line {row['line']}  {row['symbol']} order {row['order_id']}"
        if row["session"] is not None:
            where += f"  session {row['session']}"
        if row["previous_line"] is not None:
            where += (
                f"  compared with line {row['previous_line']}"
                f" ({row['previous_status']}, filled {row['previous_filled']})"
            )
        lines.extend(
            [
                where,
                f"  result {row['status']}  order {row['order_status']}  resting {resting}",
                f"  total {row['total']}  filled {row['filled']}"
                f"  remaining {row['remaining']}  withdrawn {row['withdrawn']}",
                f"  {', '.join(row['violations'])}",
            ]
        )
    if bad > len(report["examples"]):
        lines.append(f"{bad - len(report['examples'])} more inconsistent observations.")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    report = check_order_state(sys.stdin.buffer if args.source == "-" else Path(args.source))
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        publish_new(args.output.expanduser(), [(output + "\n").encode("utf-8")])
    print(output if args.json else describe(report))
    return int(not report["consistent"])
