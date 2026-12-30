"""Classify a completed insertion sequence by what was actually observable."""

from __future__ import annotations

from ...conformance.compare import Divergence, run_conformance
from ...conformance.model import BookState, ConformanceConfig, EngineMetadata
from ...conformance.protocol import AdapterFactory
from ._cases import Case
from ._sample import Reader


def _sizes(case: Case, state: BookState | None) -> dict | None:
    if state is None or len(state.books) != 1 or state.books[0].symbol != "DEPTH":
        return None
    book = state.books[0]
    rows = book.bids if case.queue == "bids" else book.asks
    return {"levels": len({row.price for row in rows}), "orders": len(rows)}


def _missing_tail(case: Case, state: BookState | None, diff: Divergence) -> bool:
    # first_difference walks common list entries before comparing lengths.
    # Also require exactly this market and no orders on the opposite side:
    # those fields can sort *after* the shorter queue in the canonical state.
    index = diff.event_index
    return (
        index > 1
        and diff.category == "book_state"
        and diff.kind == "length_mismatch"
        and diff.path == f"$.state.books[0].{case.queue}"
        and diff.reference == index
        and diff.candidate == index - 1
        and state is not None
        and len(state.books) == 1
        and state.books[0].symbol == "DEPTH"
        and state.order_count == index - 1
    )


class IdentityChange(ValueError):
    """The new process is a different build from earlier measurements."""


def measure(
    case: Case, factory: AdapterFactory, expected: EngineMetadata | None = None
) -> tuple[dict, EngineMetadata]:
    reader: Reader | None = None

    def start(config: ConformanceConfig) -> Reader:
        nonlocal reader
        candidate = factory(config)
        try:
            if not isinstance(candidate.metadata, EngineMetadata):
                raise ValueError("candidate must return engine metadata")
            if expected is not None and candidate.metadata != expected:
                raise IdentityChange(
                    f"candidate identity changed from {expected!r} to {candidate.metadata!r}"
                )
            reader = Reader(candidate)
        except Exception:
            candidate.close()
            raise
        return reader

    events = case.events()
    report = run_conformance(events, start)
    if reader is None:
        raise RuntimeError("candidate never started")
    diff = report.divergence
    index = report.compared_events
    result: dict = dict(
        name=case.name,
        side=case.queue,
        dimension=case.dimension,
        requested=case.limit,
        attempted=index,
        last_pass=index,
        first_failure=None,
        observed=_sizes(case, reader.state),
        status="pass",
        reason="matched",
        divergence=None,
    )
    if diff:
        result.update(
            status="error" if report.operational_failure else "different",
            reason="adapter_error" if report.operational_failure else "other_difference",
            first_failure=index,
            last_pass=index - 1 or None,
            divergence=diff.to_dict(),
        )
        if report.operational_failure:
            result["phase"] = reader.phase
            if diff.kind == "adapter_close_error":
                result.update(
                    last_pass=index, first_failure=None, reason="close_error", phase="close"
                )
            elif diff.close_error is not None:
                result.update(reason="close_error", phase="close")
            elif reader.inconsistent:
                result["reason"] = "inconsistent_snapshot"
            if reader.timeout_phase:
                result.update(reason="timeout", phase=reader.timeout_phase)
        else:
            if _missing_tail(case, reader.state, diff):
                tail = events[0] if case.dimension == "levels" else events[index - 1]
                result.update(
                    reason="missing_tail",
                    cause="unknown",
                    missing={"order_id": tail.order_id, "price": tail.price},
                )
            elif index == 1:
                result["reason"] = "initial_difference"
    return result, report.candidate_engine
