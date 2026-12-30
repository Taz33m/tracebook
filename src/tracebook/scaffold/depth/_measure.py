"""Classify a completed insertion sequence by what was actually observable."""

from __future__ import annotations

from ...conformance.compare import run_conformance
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


def measure(case: Case, factory: AdapterFactory) -> tuple[dict, EngineMetadata]:
    reader: Reader | None = None

    def start(config: ConformanceConfig) -> Reader:
        nonlocal reader
        reader = Reader(factory(config))
        return reader

    report = run_conformance(case.events(), start)
    if reader is None:
        raise RuntimeError("candidate never started")
    diff = report.divergence
    index = report.compared_events
    result = dict(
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
    return result, report.candidate_engine
