"""Provide a local reference even when the evaluator has only one native export."""

from __future__ import annotations

import json

from ..conformance.model import ConformanceConfig
from ..conformance.reference import ReferenceEngineAdapter
from ..events import load_market_events


def register(commands):
    parser = commands.add_parser("snapshot", help="Dump Tracebook's book at a trace checkpoint.")
    parser.add_argument("events", help="Normalized order events (CSV or JSONL).")
    parser.add_argument(
        "--at", type=int, metavar="N", help="Include the first N events (default all)."
    )
    parser.add_argument(
        "--emit",
        choices=("book", "frame", "fills", "outcomes"),
        default="book",
        help="Write the book, a protocol snapshot frame with event index, or an execution log.",
    )
    return parser


def run(args, config: ConformanceConfig) -> int:
    events = load_market_events(args.events)
    stop = len(events) if args.at is None else args.at
    if not 0 <= stop <= len(events):
        raise ValueError(f"--at must be between 0 and {len(events)} inclusive")
    engine = ReferenceEngineAdapter(config)
    log: list[dict] = []
    try:
        for index, event in enumerate(events[:stop], 1):
            outcome, fills = engine.execute(event, index)
            if args.emit == "fills":
                log.extend(fill.to_dict() for fill in fills)
            if args.emit == "outcomes":
                log.append(dict(status=outcome.status, reason=outcome.reason))
        result: object = log
        if args.emit in {"book", "frame"}:
            state = engine.snapshot().to_dict()
            result = (
                {"type": "snapshot", "index": stop, "state": state}
                if args.emit == "frame"
                else state
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    finally:
        engine.close()
    return 0
