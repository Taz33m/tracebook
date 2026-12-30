"""The record subcommands of tracebook-conformance."""

from __future__ import annotations

import argparse
import json
import sys

from ._inspect import propose_mapping
from ._output import publish


def _paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", metavar="INPUT", help="Native JSONL file, or - for stdin.")
    parser.add_argument("--output", help="New file to create. Defaults to stdout.")


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Register local recording tools on the conformance CLI."""
    parser = commands.add_parser("record", help="Inspect and translate native order commands.")
    actions = parser.add_subparsers(dest="record_action", required=True)
    inspect = actions.add_parser(
        "inspect",
        help="Propose an unreviewed mapping from local JSONL.",
        description="Draft a mapping containing field names, operation labels, and counts.",
    )
    _paths(inspect)
    inspect.add_argument(
        "--operation-field",
        metavar="POINTER",
        help="JSON Pointer to the operation code, e.g. /message/action.",
    )


def run(args: argparse.Namespace) -> int:
    """Dispatch a record subcommand inside the shared CLI error handler."""
    source = sys.stdin.buffer if args.input == "-" else args.input
    if args.record_action == "inspect":
        draft = propose_mapping(source, operation_field=args.operation_field)
        publish([(json.dumps(draft, indent=2, sort_keys=True) + "\n").encode()], args.output)
        if draft["operation_field"] is None:
            print(
                "No unique operation field. Inspect again with --operation-field.", file=sys.stderr
            )
        else:
            count = len(draft["variants"])
            rows = draft["observations"]["rows"]
            print(
                f"Draft from {rows} rows, {count} operation variants. "
                "Review every variant before translating.",
                file=sys.stderr,
            )
        return 0
    raise ValueError("unknown recording action")
