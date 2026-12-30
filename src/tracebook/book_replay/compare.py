"""Compare one L3 replay trace and localize the first observable drift."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any, Iterable, Optional

from ..conformance.model import first_difference
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    PROTOCOL_VERSION,
    BookReplayConfig,
    BookReplayError,
    BookReplayEvent,
    BookReplayObservation,
    BookReplayState,
    EngineMetadata,
    trace_sha256,
)
from .protocol import BookReplayAdapter, BookReplayAdapterFactory
from .reference import ReferenceBookReplayAdapter


@dataclass(frozen=True)
class BookReplayDivergence:
    """First observable disagreement in a book-replay trace."""

    event_index: int
    category: str
    kind: str
    path: str
    message: str
    event: Optional[dict]
    reference: Any
    candidate: Any
    snapshot_error: Optional[str] = None
    close_error: Optional[str] = None

    def to_dict(self) -> dict:
        payload = {
            "event_index": self.event_index,
            "category": self.category,
            "kind": self.kind,
            "path": self.path,
            "message": self.message,
            "event": self.event,
            "reference": self.reference,
            "candidate": self.candidate,
            "snapshot_error": self.snapshot_error,
        }
        if self.close_error is not None:
            payload["close_error"] = self.close_error
        return payload


@dataclass(frozen=True)
class BookReplayReport:
    """Stable JSON artifact for one isolated L3 replay comparison."""

    config: BookReplayConfig
    trace_name: Optional[str]
    trace_hash: str
    event_count: int
    compared_events: int
    reference_engine: EngineMetadata
    candidate_engine: EngineMetadata
    conformant: bool
    final_state_hash: Optional[str]
    divergence: Optional[BookReplayDivergence]
    verify_snapshots: bool = False

    @property
    def operational_failure(self) -> bool:
        return self.divergence is not None and (
            self.divergence.category == "protocol"
            or self.divergence.snapshot_error is not None
            or self.divergence.close_error is not None
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "artifact_type": "tracebook.book-replay.report",
            "protocol_version": PROTOCOL_VERSION,
            **({"verify_snapshots": True} if self.verify_snapshots else {}),
            "trace": {
                "name": self.trace_name,
                "sha256": self.trace_hash,
                "event_count": self.event_count,
            },
            "config": self.config.to_dict(),
            "reference_engine": self.reference_engine.to_dict(),
            "candidate_engine": self.candidate_engine.to_dict(),
            "compared_events": self.compared_events,
            "conformant": self.conformant,
            "final_state_hash": self.final_state_hash,
            "divergence": self.divergence.to_dict() if self.divergence else None,
        }


def _divergence(
    event: BookReplayEvent,
    index: int,
    category: str,
    difference: dict,
    message: str,
) -> BookReplayDivergence:
    return BookReplayDivergence(
        event_index=index,
        category=category,
        kind=difference["kind"],
        path=difference["path"],
        message=message,
        event=event.to_dict(),
        reference=difference.get("reference"),
        candidate=difference.get("candidate"),
    )


def _compare_observations(
    event: BookReplayEvent,
    index: int,
    reference: BookReplayObservation,
    candidate: BookReplayObservation,
) -> Optional[BookReplayDivergence]:
    reference_outcome = {
        "status": reference.outcome.status,
        "reason": reference.outcome.reason,
    }
    candidate_outcome = {
        "status": candidate.outcome.status,
        "reason": candidate.outcome.reason,
    }
    difference = first_difference(reference_outcome, candidate_outcome, "$.observation.outcome")
    if difference is not None:
        return _divergence(
            event,
            index,
            "outcome",
            difference,
            "candidate delta acceptance differs from the reference",
        )

    difference = first_difference(
        [fill.to_dict() for fill in reference.fills],
        [fill.to_dict() for fill in candidate.fills],
        "$.observation.fills",
    )
    if difference is not None:
        return _divergence(
            event,
            index,
            "simulated_fills",
            difference,
            "candidate simulated fills differ from the reference",
        )

    if reference.order_count != candidate.order_count:
        return BookReplayDivergence(
            event_index=index,
            category="book_state",
            kind="value_mismatch",
            path="$.observation.order_count",
            message="candidate mirrored-order count differs from the reference",
            event=event.to_dict(),
            reference=reference.order_count,
            candidate=candidate.order_count,
        )
    if reference.state_hash != candidate.state_hash:
        return BookReplayDivergence(
            event_index=index,
            category="book_state",
            kind="value_mismatch",
            path="$.observation.state_hash",
            message="candidate mirrored state differs from the reference",
            event=event.to_dict(),
            reference=reference.state_hash,
            candidate=candidate.state_hash,
        )
    return None


def _check_snapshot(
    index: int,
    event: Optional[BookReplayEvent],
    reference_state: BookReplayState,
    candidate: BookReplayAdapter,
    observation: Optional[BookReplayObservation],
    *,
    final: bool,
) -> Optional[BookReplayDivergence]:
    """Validate snapshot evidence before attributing differences to book semantics."""
    event_payload = event.to_dict() if event else None
    stage = "final " if final else ""
    try:
        candidate_state = candidate.snapshot()
        if not isinstance(candidate_state, BookReplayState):
            raise BookReplayError("candidate snapshot must return BookReplayState")
        candidate_digest = candidate_state.digest()
        candidate_count = candidate_state.order_count
        candidate_payload = candidate_state.to_dict()
    except Exception as exc:
        message = f"candidate {stage}snapshot failed: {exc}"
        return BookReplayDivergence(
            event_index=index,
            category="protocol",
            kind="adapter_error",
            path="$.state",
            message=message,
            event=event_payload,
            reference="valid final snapshot" if final else "valid candidate snapshot",
            candidate=None,
            snapshot_error=None if final else message,
        )

    if observation is not None and candidate_digest != observation.state_hash:
        return BookReplayDivergence(
            event_index=index,
            category="protocol",
            kind="invalid_state_hash",
            path="$.observation.state_hash",
            message=f"candidate {stage}state_hash does not describe its snapshot",
            event=event_payload,
            reference=candidate_digest,
            candidate=observation.state_hash,
        )
    if observation is not None and candidate_count != observation.order_count:
        return BookReplayDivergence(
            event_index=index,
            category="protocol",
            kind="invalid_order_count",
            path="$.observation.order_count",
            message="candidate order count does not describe its snapshot",
            event=event_payload,
            reference=candidate_count,
            candidate=observation.order_count,
        )
    difference = first_difference(reference_state.to_dict(), candidate_payload, "$.state")
    if difference is None:
        return None
    return BookReplayDivergence(
        event_index=index,
        category="book_state",
        kind=difference["kind"],
        path=difference["path"],
        message=(
            "candidate final L3 state differs from the reference"
            if final
            else "candidate L3 orders or queue priority differ from the reference"
        ),
        event=event_payload,
        reference=difference.get("reference"),
        candidate=difference.get("candidate"),
    )


def _protocol_divergence(
    event: BookReplayEvent,
    index: int,
    exc: Exception,
) -> BookReplayDivergence:
    return BookReplayDivergence(
        event_index=index,
        category="protocol",
        kind="adapter_error",
        path="$",
        message=str(exc),
        event=event.to_dict(),
        reference="valid observation",
        candidate=None,
    )


def run_book_replay(
    events: Iterable[BookReplayEvent],
    candidate_factory: BookReplayAdapterFactory,
    config: Optional[BookReplayConfig] = None,
    trace_name: Optional[str] = None,
    *,
    verify_snapshots: bool = False,
) -> BookReplayReport:
    """Compare one candidate book mirror and stop at its first drift."""
    if not isinstance(verify_snapshots, bool):
        raise BookReplayError("verify_snapshots must be a boolean")
    normalized_events = list(events)
    if any(not isinstance(event, BookReplayEvent) for event in normalized_events):
        raise BookReplayError("book-replay traces contain only BookReplayEvent values")
    config = config or BookReplayConfig()
    reference = ReferenceBookReplayAdapter(config)
    candidate = candidate_factory(config)
    candidate_metadata = getattr(candidate, "metadata", None)
    if not isinstance(candidate_metadata, EngineMetadata):
        with suppress(Exception):
            candidate.close()
        reference.close()
        raise BookReplayError("candidate adapter metadata must be EngineMetadata")

    divergence: Optional[BookReplayDivergence] = None
    compared_events = 0
    final_state_hash: Optional[str] = None
    close_error: Optional[Exception] = None

    try:
        for index, event in enumerate(normalized_events, 1):
            reference_observation = reference.apply(event, index)
            try:
                candidate_observation = candidate.apply(event, index)
                if not isinstance(candidate_observation, BookReplayObservation):
                    raise BookReplayError("candidate apply() must return BookReplayObservation")
                if candidate_observation.index != index:
                    raise BookReplayError(
                        f"candidate observation index {candidate_observation.index} "
                        f"does not match event {index}"
                    )
            except Exception as exc:
                divergence = _protocol_divergence(event, index, exc)
                compared_events = index
                break
            compared_events = index
            divergence = _compare_observations(
                event,
                index,
                reference_observation,
                candidate_observation,
            )
            if divergence is not None and divergence.category != "book_state":
                break
            final = index == len(normalized_events) and divergence is None
            if verify_snapshots or divergence is not None or final:
                reference_state = reference.snapshot()
                if final:
                    final_state_hash = reference_state.digest()
                # Strict mode uses the same diagnostics at every boundary so
                # rerunning a failed prefix reproduces the original evidence.
                divergence = (
                    _check_snapshot(
                        index,
                        event,
                        reference_state,
                        candidate,
                        candidate_observation,
                        final=final and not verify_snapshots,
                    )
                    or divergence
                )
                if divergence is not None:
                    break

        if not normalized_events:
            reference_state = reference.snapshot()
            final_state_hash = reference_state.digest()
            divergence = _check_snapshot(0, None, reference_state, candidate, None, final=True)
    finally:
        try:
            candidate.close()
        except Exception as exc:
            close_error = exc
        reference.close()

    if close_error is not None:
        if divergence is None:
            closed_event = normalized_events[compared_events - 1] if compared_events else None
            divergence = BookReplayDivergence(
                event_index=compared_events,
                category="protocol",
                kind="adapter_close_error",
                path="$",
                message=f"candidate close failed: {close_error}",
                event=closed_event.to_dict() if closed_event else None,
                reference="clean adapter shutdown",
                candidate=None,
            )
        else:
            divergence = replace(divergence, close_error=f"candidate close failed: {close_error}")

    return BookReplayReport(
        config=config,
        trace_name=trace_name,
        trace_hash=trace_sha256(normalized_events),
        event_count=len(normalized_events),
        compared_events=compared_events,
        reference_engine=reference.metadata,
        candidate_engine=candidate_metadata,
        conformant=divergence is None,
        final_state_hash=final_state_hash,
        divergence=divergence,
        verify_snapshots=verify_snapshots,
    )


__all__ = [
    "BookReplayDivergence",
    "BookReplayReport",
    "run_book_replay",
]
