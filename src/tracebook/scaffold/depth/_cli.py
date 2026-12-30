"""Opt in to depth measurements without a generated project or doctor fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ...conformance.protocol import AdapterFactory
from ._cases import DEFAULT, MAXIMUM, plan
from ._format import render
from ._report import probe
from ._trace import destination, save


def register(commands) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "probe-depth",
        help="Check visibility of price levels and orders sharing a price on each side.",
        description=(
            "Use four fresh candidates and read the full snapshot after each insertion. "
            "Place all options before --candidate."
        ),
    )
    for option, label in (("levels", "Distinct prices"), ("orders", "Orders at one price")):
        parser.add_argument(
            "--" + option,
            type=int,
            default=DEFAULT,
            help=f"{label} per side. Range 1–{MAXIMUM}, default {DEFAULT}.",
        )
    parser.add_argument("--json", action="store_true", help="Print a structured depth report.")
    parser.add_argument(
        "--save-trace",
        type=Path,
        metavar="FILE",
        help="Save the first failed sequence through the attempted event to a new .jsonl file.",
    )
    return parser


def run(args: argparse.Namespace, factory: AdapterFactory) -> int:
    path = destination(args.save_trace) if args.save_trace is not None else None
    report = probe(factory, levels=args.levels, orders=args.orders)
    if path is not None and report["first_failure"]:
        save(path, plan(**report["limits"]), report["first_failure"])
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(render(report))
        if path is not None and not report["first_failure"]:
            print("No failing sequence to save.")
    return 2 if report["errors"] else int(report["different"] > 0)
