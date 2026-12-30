"""Inspect the reference state at an event boundary without a candidate."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Iterable, Optional

from .campaign import book_replay_coverage_events, measure_book_replay_coverage
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    BookReplayConfig,
    BookReplayError,
    BookReplayEvent,
    BookReplayObservation,
    BookReplayState,
    _quantity_context,
    canonical_decimal,
    trace_sha256,
)
from .reference import ReferenceBookReplayAdapter


def _position(state: BookReplayState, event: BookReplayEvent) -> Optional[dict]:
    for book in state.books:
        if book.symbol != event.symbol:
            continue
        for side, orders in (("BUY", book.bids), ("SELL", book.asks)):
            positions: Counter[str] = Counter()
            for order in orders:
                positions[order.price] += 1
                if order.order_id == event.order_id:
                    return {**order.to_dict(), "side": side, "position": positions[order.price]}
    return None


def _explain(
    event: BookReplayEvent,
    before: BookReplayState,
    after: BookReplayState,
    observation: BookReplayObservation,
) -> dict:
    if event.op != "probe":
        previous, current = _position(before, event), _position(after, event)
        effect = {"add": "appended", "delete": "removed"}.get(event.op, "retained")
        if observation.outcome.status == "rejected":
            effect = "rejected"
        elif previous and current and any(previous[k] != current[k] for k in ("price", "side")):
            effect = "requeued"
        return {"effect": effect, "before": previous, "after": current}
    book = next((book for book in before.books if book.symbol == event.symbol), None)
    resting = () if book is None else (book.asks if event.side == "BUY" else book.bids)
    remaining = Decimal(event.quantity or "0")
    segments = []
    for order, fill in zip(resting, observation.fills):
        quantity = Decimal(fill.quantity)
        remaining = _quantity_context(remaining, quantity).subtract(remaining, quantity)
        segments.append(
            {
                **fill.to_dict(),
                "order_id": order.order_id,
                "available": order.quantity,
                "partial": quantity < Decimal(order.quantity),
            }
        )
    return {
        "effect": "probe",
        "segments": segments,
        "unfilled": canonical_decimal(remaining),
        "stop": (
            "filled"
            if not remaining
            else ("limit" if len(resting) > len(segments) else "exhausted")
        ),
    }


def inspect_book_replay(
    events: Iterable[BookReplayEvent],
    *,
    at_event: Optional[int] = None,
    explain: bool = False,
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
    before = None
    try:
        for index, event in enumerate(prefix, 1):
            if explain and index == stop:
                before = reference.snapshot()
            observation = reference.apply(event, index)
            operations[event.op] += 1
            if observation.outcome.reason is not None:
                rejections[observation.outcome.reason] += 1
        state = reference.snapshot()
    finally:
        reference.close()

    return {
        **(
            {"explanation": _explain(prefix[-1], before, state, observation)}
            if before is not None and observation is not None
            else {}
        ),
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
            **({"first_coverage_events": book_replay_coverage_events(prefix)} if explain else {}),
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
