"""The record subcommands of tracebook-conformance."""

from __future__ import annotations

import argparse
import codecs
import json
import os
import sys
from pathlib import Path

from .._paths import paths_overlap
from ..conformance.model import canonical_event_jsonl_line
from ..events import MarketReplayError, load_market_events
from ._check import check_recording
from ._input import RecordingError, decode_object, open_source
from ._inspect import propose_mapping
from ._output import publish
from ._source import INPUT_FORMATS
from ._translate import translate_recording

MAX_MAPPING = 8 * 1024 * 1024


def _read_mapping(path: Path) -> dict:
    with open_source(path) as handle:
        data = handle.read(MAX_MAPPING + 1)
    if len(data) > MAX_MAPPING:
        raise RecordingError(f"mapping exceeds {MAX_MAPPING} bytes")
    return decode_object(data.removeprefix(codecs.BOM_UTF8), "mapping")


def _paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", metavar="INPUT", help="Native command file, or - for stdin.")
    parser.add_argument(
        "--input-format",
        choices=INPUT_FORMATS,
        default="jsonl",
        help="Native encoding (default jsonl). Select csv explicitly, including for .csv files.",
    )
    parser.add_argument("--output", help="New file to create. Defaults to stdout.")


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Register local recording tools on the conformance CLI."""
    parser = commands.add_parser("record", help="Inspect and translate native order commands.")
    actions = parser.add_subparsers(dest="record_action", required=True)
    inspect = actions.add_parser(
        "inspect",
        help="Propose an unreviewed mapping from native commands.",
        description="Draft a mapping containing field names, operation labels, and counts.",
    )
    _paths(inspect)
    inspect.add_argument(
        "--operation-field",
        metavar="POINTER",
        help="JSON Pointer to the operation code, e.g. /message/action.",
    )

    inspect.add_argument(
        "--mapping-only",
        action="store_true",
        help="Write only editable mapping fields, without shape observations.",
    )

    for name, summary in (
        ("translate", "Convert reviewed commands to canonical replay JSONL."),
        ("check", "Summarize mapped commands and hash the trace without running an engine."),
    ):
        action = actions.add_parser(name, help=summary, description=summary)
        _paths(action)
        action.add_argument(
            "--mapping", required=True, type=Path, help="Reviewed local mapping JSON file."
        )

        if name == "check":
            action.add_argument(
                "--expected",
                type=Path,
                help="Compare with an independently normalized replay fixture in source order.",
            )


def _same_recording(source: str, expected: Path) -> bool:
    if source != "-":
        return paths_overlap([source, expected])
    # Redirection can also open the expected fixture as standard input.
    try:
        descriptor = sys.stdin.buffer.fileno()
    except (AttributeError, OSError):
        return False
    return os.path.samestat(os.fstat(descriptor), expected.expanduser().stat())


def run(args: argparse.Namespace) -> int:
    """Dispatch a record subcommand inside the shared CLI error handler."""
    source = sys.stdin.buffer if args.input == "-" else args.input
    if args.record_action == "inspect":
        draft = propose_mapping(
            source, operation_field=args.operation_field, input_format=args.input_format
        )
        rows = draft["observations"]["rows"]
        if args.mapping_only:
            if draft["operation_field"] is None:
                raise RecordingError(
                    "no unique operation field; set --operation-field or omit --mapping-only"
                )
            del draft["observations"]
            for variant in draft["variants"]:
                del variant["observations"]
        payload = (json.dumps(draft, indent=2) + "\n").encode()
        if len(payload) > MAX_MAPPING:
            raise RecordingError("draft exceeds mapping size limit; inspect a smaller sample")
        publish([payload], args.output)
        if draft["operation_field"] is None:
            print(
                "No unique operation field. Inspect again with --operation-field.", file=sys.stderr
            )
        else:
            count = len(draft["variants"])
            print(
                f"Draft from {rows} rows, {count} operation variants. "
                "Review every variant before translating.",
                file=sys.stderr,
            )
        return 0
    if args.record_action == "check":
        if args.expected is not None and _same_recording(args.input, args.expected):
            raise RecordingError("--expected must be independent of the native recording")
        try:
            expected = load_market_events(args.expected) if args.expected is not None else None
        except MarketReplayError:
            raise RecordingError("cannot load --expected as a normalized replay fixture") from None
        summary = check_recording(
            source, _read_mapping(args.mapping), input_format=args.input_format, expected=expected
        )
        publish([(json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()], args.output)
        return 0
    if args.record_action == "translate":
        events = translate_recording(
            source, _read_mapping(args.mapping), input_format=args.input_format
        )
        publish((canonical_event_jsonl_line(event) for event in events), args.output)
        return 0
    raise ValueError("unknown recording action")
