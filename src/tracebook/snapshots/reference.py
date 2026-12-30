"""Provide a local reference even when the evaluator has only one native export."""

from __future__ import annotations

import json

from ..conformance.model import ConformanceConfig
from ..conformance.reference import ReferenceEngineAdapter
from ..events import load_market_events
from ..events.market_replay import _iter_market_events
from .series_inputs import EventPrefix


def register(commands):
    parser = commands.add_parser("snapshot", help="Dump Tracebook's book at a trace checkpoint.")
    parser.add_argument("events", help="Normalized order events (CSV or JSONL).")
    parser.add_argument(
        "--at", type=int, metavar="N", help="Include the first N events (default all)."
    )
    parser.add_argument(
        "--emit",
        choices=("book", "frame", "frames", "fills", "outcomes"),
        default="book",
        help="Write a book, one indexed frame, a JSONL frame series or an execution log.",
    )
    parser.add_argument(
        "--every",
        type=int,
        metavar="N",
        help="For --emit frames, sample every N events (default 1) and always include the end.",
    )
    parser.add_argument(
        "--initial",
        action="store_true",
        help="For --emit frames, start with the initial book at event index zero.",
    )
    parser.add_argument(
        "--input-digests",
        action="store_true",
        help="For --emit frames, include the normalized input prefix SHA-256 at each checkpoint.",
    )
    return parser


def _write_frame(engine: ReferenceEngineAdapter, index: int, prefix: EventPrefix | None) -> None:
    frame = {"type": "snapshot", "index": index, "state": engine.snapshot().to_dict()}
    if prefix is not None:
        frame["input_sha256"] = prefix.sha256
    print(json.dumps(frame, separators=(",", ":"), allow_nan=False))


def _emit_frames(args, config: ConformanceConfig) -> int:
    every = args.every if args.every is not None else 1
    if every < 1:
        raise ValueError("--every must be positive")
    if args.at is not None and args.at < 0:
        raise ValueError("--at must be nonnegative")

    engine = ReferenceEngineAdapter(config)
    prefix = EventPrefix() if args.input_digests else None
    processed = 0
    emitted = -1
    try:
        for index, event in enumerate(_iter_market_events(args.events), 1):
            if args.at is not None and index > args.at:
                continue  # still validate the remainder of the input
            if args.initial and index == 1:
                _write_frame(engine, 0, prefix)
                emitted = 0
            if prefix is not None:
                prefix.append(event)
            engine.execute(event, index)
            processed = index
            if index % every == 0:
                _write_frame(engine, index, prefix)
                emitted = index
        if args.at is not None and processed < args.at:
            raise ValueError(f"--at must be between 0 and {processed} inclusive")
        if emitted != processed:
            _write_frame(engine, processed, prefix)
    finally:
        engine.close()
    return 0


def run(args, config: ConformanceConfig) -> int:
    if args.emit == "frames":
        return _emit_frames(args, config)
    if args.input_digests:
        raise ValueError("--input-digests requires --emit frames")
    if args.every is not None or args.initial:
        raise ValueError("--every and --initial require --emit frames")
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
