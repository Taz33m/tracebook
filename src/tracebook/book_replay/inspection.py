"""Inspect the reference state at an event boundary without a candidate."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Optional

from .campaign import measure_book_replay_coverage
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    BookReplayConfig,
    BookReplayError,
    BookReplayEvent,
    trace_sha256,
)
from .reference import ReferenceBookReplayAdapter


def inspect_book_replay(
    events: Iterable[BookReplayEvent],
    *,
    at_event: Optional[int] = None,
    trace_name: Optional[str] = None,
) -> dict:
    """Build a reference-only JSON inspection, including the full and prefix digests."""
    trace = tuple(events)
    if any(not isinstance(event, BookReplayEvent) for event in trace):
        raise BookReplayError("book-replay traces contain only BookReplayEvent values")
    stop = len(trace) if at_event is None else at_event
    if type(stop) is not int or not 0 <= stop <= len(trace):
        raise BookReplayError(f"at_event must be an integer between 0 and {len(trace)}")
    prefix = trace[:stop]
    operations: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    config = BookReplayConfig()
    reference = ReferenceBookReplayAdapter(config)
    observation = None
    try:
        for index, event in enumerate(prefix, 1):
            observation = reference.apply(event, index)
            operations[event.op] += 1
            if observation.outcome.reason is not None:
                rejections[observation.outcome.reason] += 1
        state = reference.snapshot()
    finally:
        reference.close()

    return {
        "artifact_type": "tracebook.book-replay.inspection",
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "config": config.to_dict(),
        "reference_engine": reference.metadata.to_dict(),
        "trace": {
            "name": trace_name,
            "event_count": len(trace),
            "sha256": trace_sha256(trace),
        },
        "prefix": {
            "event_count": stop,
            "sha256": trace_sha256(prefix),
            "operations": dict(operations),
            "rejections": dict(rejections),
            "semantic_coverage": measure_book_replay_coverage([prefix]).to_dict(),
        },
        "event": prefix[-1].to_dict() if prefix else None,
        "observation": observation.to_dict() if observation else None,
        "state": state.to_dict(),
        "state_hash": state.digest(),
        "order_count": state.order_count,
    }


__all__ = ["inspect_book_replay"]
