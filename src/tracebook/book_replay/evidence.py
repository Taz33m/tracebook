"""Read saved L3 semantic failures without trusting paths or commands in a report."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Iterable

from ..conformance.model import first_difference
from .campaign import (
    BOOK_REPLAY_GENERATOR_VERSION,
    _campaign_id,
    _failure_id,
    book_replay_trace_seed,
    generate_book_replay_trace,
)
from .compare import BookReplayDivergence, BookReplayReport
from .inspection import inspect_book_replay
from .minimize import same_book_replay_failure
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    PROFILE_NAME,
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


def _passing_control(
    data: Any, trace: tuple[BookReplayEvent, ...], candidate: BookReplayReport
) -> BookReplayReport:
    payload = _object(data, "control report")
    try:
        engine = EngineMetadata.from_dict(payload.get("candidate_engine", {}))
    except ValueError as exc:
        raise BookReplayError(f"invalid control metadata: {exc}") from exc
    report = replace(
        candidate,
        candidate_engine=engine,
        compared_events=len(trace),
        final_state_hash=inspect_book_replay(trace)["state_hash"],
        conformant=True,
        divergence=None,
    )
    _expect(payload, report.to_dict(), "control report")
    return report


def _reduction(payload: dict, trace: tuple[BookReplayEvent, ...]) -> SavedBookReplay:
    _header(payload, "minimization")
    initial = _failure(_object(payload.get("original_report"), "original report"), trace)
    indexes = payload.get("retained_event_indexes")
    if (
        not isinstance(indexes, list)
        or not indexes
        or any(type(i) is not int or i < 1 for i in indexes)
        or sorted(set(indexes)) != indexes
        or indexes[-1] != initial.compared_events
    ):
        raise BookReplayError("invalid retained event indexes or missing original trigger")
    reduced = tuple(trace[i - 1] for i in indexes)
    report = _failure(_object(payload.get("book_replay_report"), "reduced report"), reduced)
    if (
        report.compared_events != len(reduced)
        or initial.verify_snapshots != report.verify_snapshots
        or initial.reference_engine != report.reference_engine
        or initial.candidate_engine != report.candidate_engine
        or not same_book_replay_failure(initial, report)
    ):
        raise BookReplayError("reduction changed the original failure, engine or snapshot mode")
    _expect(payload.get("original_event_count"), len(trace), "original length")
    _expect(payload.get("minimized_event_count"), len(reduced), "reduced length")
    _expect(payload.get("minimized_trace_sha256"), report.trace_hash, "reduced digest")
    _expect(
        payload.get("target_category"),
        report.divergence.category if report.divergence else None,
        "target category",
    )
    _positive_int(payload.get("runs"), "candidate runs")
    percent = payload.get("reduction_percent")
    expected = 100.0 * (len(trace) - len(reduced)) / len(trace)
    if not isinstance(percent, (Decimal, float)) or Decimal(str(percent)) != Decimal(str(expected)):
        raise BookReplayError("inconsistent reduction percentage")
    minimal = payload.get("one_minimal")
    if type(minimal) is not bool or payload.get("budget_exhausted") is not (not minimal):
        raise BookReplayError("inconsistent minimization status")
    control = None
    if {"control_report", "original_control_report", "control_runs"} & payload.keys():
        _positive_int(payload.get("control_runs"), "control runs")
        before = _passing_control(payload.get("original_control_report"), trace, initial)
        control = _passing_control(payload.get("control_report"), reduced, report)
        if before.candidate_engine != control.candidate_engine:
            raise BookReplayError("control metadata changed during reduction")
    return SavedBookReplay(reduced, report, tuple(indexes), control)


def _campaign(payload: dict) -> SavedBookReplay:
    """Regenerate only the embedded failing prefix, independent of untrusted run counts."""
    _header(payload, "campaign")
    _expect(payload.get("generator_version"), BOOK_REPLAY_GENERATOR_VERSION, "generator version")
    _expect(payload.get("profile"), PROFILE_NAME, "profile")
    _expect(payload.get("config"), BookReplayConfig().to_dict(), "config")
    _expect(payload.get("conformant"), False, "campaign verdict")
    failure = _object(payload.get("failure"), "campaign failure")
    index = _positive_int(failure.get("trace_index"), "trace index")
    requested = _positive_int(payload.get("requested_traces"), "requested_traces")
    count = _positive_int(payload.get("events_per_trace"), "events_per_trace")
    rows = payload.get("traces")
    if not isinstance(rows, list) or len(rows) != index or index > requested:
        raise BookReplayError("inconsistent failed campaign trace index")
    _expect(payload.get("completed_traces"), index, "completed traces")
    _expect(payload.get("generated_events"), index * count, "generated events")
    row = _object(rows[-1], "failed trace")
    seed = book_replay_trace_seed(payload.get("seed", -1), index)
    identifier = _campaign_id(payload["seed"], requested, count)
    _expect(payload.get("campaign_id"), identifier, "campaign ID")
    _expect(row.get("index"), index, "trace index")
    _expect(row.get("seed"), seed, "trace seed")
    _expect(row.get("event_count"), count, "generated trace length")
    _expect(row.get("conformant"), False, "trace verdict")
    original = failure.get("original_events")
    if not isinstance(original, list) or not 0 < len(original) <= count:
        raise BookReplayError("invalid saved campaign prefix")
    prefix = generate_book_replay_trace(seed, len(original))
    _expect(original, [event.to_dict() for event in prefix], "generated prefix")
    reduced = _object(failure.get("minimization"), "minimization")
    saved = _reduction(reduced, prefix)
    _expect(reduced["original_report"]["compared_events"], len(prefix), "prefix length")
    _expect(payload.get("candidate_runs"), index + reduced["runs"], "candidate run count")
    budget = _positive_int(payload.get("max_minimize_runs"), "campaign reduction budget")
    if budget < reduced["runs"] or (reduced["budget_exhausted"] and reduced["runs"] != budget):
        raise BookReplayError("inconsistent campaign reduction budget")
    if saved.control is None:
        if "control_runs" in payload or "control_report" in row:
            raise BookReplayError("missing paired campaign reduction")
    else:
        _expect(
            payload.get("control_runs"), index + reduced["control_runs"], "campaign control runs"
        )
        full_control = _object(row.get("control_report"), "campaign control report")
        _header(full_control, "report")
        _expect(
            full_control.get("candidate_engine"),
            saved.control.candidate_engine.to_dict(),
            "campaign control engine",
        )
        _expect(full_control.get("conformant"), True, "campaign control verdict")
        _expect(full_control.get("divergence"), None, "campaign control difference")
        _expect(full_control.get("compared_events"), count, "campaign control length")
        _expect(
            full_control.get("verify_snapshots", False),
            saved.control.verify_snapshots,
            "campaign control snapshot policy",
        )
        full_trace = _object(full_control.get("trace"), "campaign control trace")
        _expect(full_trace.get("sha256"), row.get("trace_sha256"), "campaign control trace hash")
        _expect(full_trace.get("event_count"), count, "campaign control trace length")
    _expect(
        payload.get("candidate_engine"), saved.report.candidate_engine.to_dict(), "campaign engine"
    )
    _expect(
        payload.get("verify_snapshots", False), saved.report.verify_snapshots, "snapshot policy"
    )
    _expect(failure.get("original_report"), reduced["original_report"], "campaign replay")
    divergence = reduced["original_report"]["divergence"]
    _expect(
        failure.get("failure_class"),
        f"{divergence['category']}:{divergence['kind']}",
        "failure class",
    )
    _expect(row.get("compared_events"), len(prefix), "compared events")
    _expect(row.get("divergence"), divergence, "trace failure")
    _expect(failure.get("original_divergence_event"), len(prefix), "trigger index")
    _expect(failure.get("original_trace_sha256"), trace_sha256(prefix), "prefix digest")
    _expect(
        failure.get("minimized_events"),
        [event.to_dict() for event in saved.events],
        "reduced events",
    )
    for field in (
        "original_event_count",
        "minimized_trace_sha256",
        "minimized_event_count",
        "one_minimal",
        "budget_exhausted",
    ):
        _expect(failure.get(field), reduced[field], field)
    expected_id = _failure_id(
        identifier,
        index,
        trace_sha256(prefix),
        saved.report.trace_hash,
        reduced["book_replay_report"]["divergence"],
    )
    _expect(failure.get("failure_id"), expected_id, "failure ID")
    return saved


def read_book_replay_evidence(
    payload: dict,
    events: Iterable[BookReplayEvent] | None = None,
) -> SavedBookReplay:
    """Validate saved failure evidence against explicit local input."""
    _object(payload, "evidence")
    if payload.get("artifact_type") == "tracebook.book-replay.campaign":
        if events is not None:
            raise BookReplayError("campaign evidence already contains its own trace")
        return _campaign(payload)
    if events is None:
        raise BookReplayError("supply --events with the original trace")
    trace = tuple(events)
    if any(not isinstance(e, BookReplayEvent) for e in trace):
        raise BookReplayError("invalid event in source trace")
    if payload.get("artifact_type") == "tracebook.book-replay.comparison":
        _header(payload, "comparison")
        _expect(payload.get("verdict"), "regression", "paired regression verdict")
        report = _failure(_object(payload.get("candidate_report"), "candidate report"), trace)
        control = _passing_control(payload.get("control_report"), trace, report)
        return SavedBookReplay(trace, report, tuple(range(1, len(trace) + 1)), control)
    if payload.get("artifact_type") == "tracebook.book-replay.minimization":
        return _reduction(payload, trace)
    report = _failure(payload, trace)
    return SavedBookReplay(trace, report, tuple(range(1, len(trace) + 1)))
