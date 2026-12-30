"""Read saved L3 semantic failures without trusting paths or commands in a report."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from ..conformance.model import first_difference
from .compare import BookReplayDivergence, BookReplayReport
from .inspection import inspect_book_replay
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    BookReplayConfig,
    BookReplayError,
    BookReplayEvent,
    EngineMetadata,
    trace_sha256,
    _positive_int,
    _positive_decimal,
    _symbol,
)


@dataclass(frozen=True)
class SavedBookReplay:
    events: tuple[BookReplayEvent, ...]
    report: BookReplayReport
    source_indexes: tuple[int, ...]
    control: BookReplayReport | None = None


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise BookReplayError(f"{label} must be an object")
    return value


def _expect(value: Any, expected: Any, label: str) -> None:
    diff = first_difference(expected, value)
    if diff:
        raise BookReplayError(f"inconsistent {label} at {diff['path']}")


def _header(payload: dict, kind: str) -> None:
    _expect(payload.get("artifact_type"), f"tracebook.book-replay.{kind}", "artifact type")
    _expect(payload.get("schema_version"), ARTIFACT_SCHEMA_VERSION, "schema version")


_PATHS = {
    "outcome": r"\$\.observation\.outcome\.(status|reason)",
    "simulated_fills": r"\$\.observation\.fills(?:\[\d+\]\.(price|quantity))?",
    "book_state": (
        r"\$\.state\.books(?:\[\d+\]\.(?:symbol|(?:bids|asks)"
        r"(?:\[\d+\]\.(?:order_id|price|quantity))?))?"
    ),
}


def _validate_field(drift: BookReplayDivergence, inspection: dict) -> None:
    if not isinstance(drift.category, str) or drift.category not in _PATHS:
        raise BookReplayError("a semantic failure is required")
    if not isinstance(drift.path, str) or not re.fullmatch(_PATHS[drift.category], drift.path):
        raise BookReplayError("unsupported saved divergence path")
    value = inspection
    try:
        for field, index in re.findall(r"\.(\w+)|\[(\d+)\]", drift.path):
            value = value[field] if field else value[int(index)]
    except (KeyError, IndexError, TypeError) as exc:
        raise BookReplayError("saved field absent from reference") from exc
    if isinstance(value, list):
        value = len(value)
        kind = "length_mismatch"
    else:
        kind = "type_mismatch" if type(value) is not type(drift.candidate) else "value_mismatch"
    _expect(drift.reference, value, "reference value")
    if drift.kind != kind or drift.candidate == value:
        raise BookReplayError("invalid saved field difference")
    if drift.path.endswith(".reason"):
        if drift.candidate is not None and (
            not isinstance(drift.candidate, str)
            or not re.fullmatch(r"[A-Z][A-Z0-9_]*", drift.candidate)
        ):
            raise BookReplayError("invalid saved rejection code")
    elif type(drift.candidate) is not type(value):
        raise BookReplayError("invalid candidate field type")
    elif isinstance(value, int) and drift.candidate < int(drift.path.endswith(".order_id")):
        raise BookReplayError("invalid saved count or order ID")
    elif drift.path.endswith((".price", ".quantity")):
        _expect(
            drift.candidate, _positive_decimal(drift.candidate, "candidate"), "candidate decimal"
        )
    elif drift.path.endswith(".symbol"):
        _expect(drift.candidate, _symbol(drift.candidate), "candidate symbol")
    elif drift.path.endswith(".status") and drift.candidate not in {"applied", "rejected"}:
        raise BookReplayError("invalid saved outcome status")


def _failure(data: dict, trace: tuple[BookReplayEvent, ...]) -> BookReplayReport:
    _header(data, "report")
    metadata = _object(data.get("trace"), "trace")
    name = metadata.get("name")
    if name is not None and not isinstance(name, str):
        raise BookReplayError("invalid trace name")
    index = _positive_int(data.get("compared_events"), "compared_events")
    if index > len(trace):
        raise BookReplayError("failure index outside trace")
    strict = data.get("verify_snapshots", False)
    if type(strict) is not bool:
        raise BookReplayError("invalid snapshot verification mode")
    try:
        drift = BookReplayDivergence(**_object(data.get("divergence"), "divergence"))
        expected = BookReplayReport(
            BookReplayConfig(),
            name,
            trace_sha256(trace),
            len(trace),
            index,
            EngineMetadata.from_dict(data.get("reference_engine", {})),
            EngineMetadata.from_dict(data.get("candidate_engine", {})),
            False,
            None,
            drift,
            strict,
        )
    except (TypeError, ValueError) as exc:
        raise BookReplayError(f"invalid saved report: {exc}") from exc
    _expect(data, expected.to_dict(), "report")
    if expected.operational_failure or not isinstance(drift.message, str):
        raise BookReplayError("a semantic failure is required")
    _expect(drift.event_index, index, "failure index")
    _expect(drift.event, trace[index - 1].to_dict(), "trigger")
    _validate_field(drift, inspect_book_replay(trace, at_event=index))
    return expected


def read_book_replay_evidence(
    payload: dict,
    events: Iterable[BookReplayEvent] | None = None,
) -> SavedBookReplay:
    """Validate saved failure evidence against explicit local input."""
    _object(payload, "evidence")
    if events is None:
        raise BookReplayError("supply --events with the original trace")
    trace = tuple(events)
    if any(not isinstance(e, BookReplayEvent) for e in trace):
        raise BookReplayError("invalid event in source trace")
    report = _failure(payload, trace)
    return SavedBookReplay(trace, report, tuple(range(1, len(trace) + 1)))
