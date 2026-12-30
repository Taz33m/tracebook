"""Check a reviewed mapping against a full recording without exporting commands."""

from __future__ import annotations

import hashlib
from collections import Counter
from contextlib import closing
from typing import Any, Iterable, Iterator

from ..conformance.model import canonical_event_jsonl_line
from ..core.order import NO_OWNER
from ..events import MarketEvent
from ._files import open_expected
from ._input import RecordingError, Source
from ._translate import prepare_translation


def check_recording(
    source: Source,
    mapping: object,
    *,
    input_format: str = "jsonl",
    expected: Iterable[MarketEvent] | None = None,
) -> dict[str, Any]:
    """Return translation coverage and the canonical trace hash, without running an engine."""
    with open_expected(expected) as reference:
        events, tables = prepare_translation(source, mapping, input_format)
        with closing(events):
            report = _summarize(events, reference)
    if tables:
        report["identifiers"] = {field: table.summary() for field, table in tables.items()}
    return report


def _summarize(
    events: Iterable[tuple[int, MarketEvent]], reference: Iterator[MarketEvent] | None
) -> dict[str, Any]:
    digest = hashlib.sha256()
    operations: Counter[str] = Counter()
    instructions: Counter[str] = Counter()
    anonymous = unstamped = 0
    for index, (number, event) in enumerate(events, 1):
        if reference is not None:
            match = next(reference, None)
            if match is None:
                raise RecordingError(
                    f"event {index}: translated trace exceeds expected length at line {number}"
                )
            # Base events compare all normalized fields. Keep field-level
            # diagnostics and the public projection of any extended event.
            if type(match) is not MarketEvent or match != event:
                fields = match.to_dict()
                changed = sorted(k for k, v in event.to_dict().items() if fields[k] != v)
                if changed:
                    raise RecordingError(
                        f"event {index}: differs from expected fields {', '.join(changed)} "
                        f"at line {number}"
                    )
        digest.update(canonical_event_jsonl_line(event))
        operations[event.op] += 1
        if event.op == "new":
            instructions[event.order_type.name] += 1
            anonymous += event.owner == NO_OWNER
        unstamped += event.timestamp_ns is None
    if reference is not None and next(reference, None) is not None:
        raise RecordingError(f"event {sum(operations.values()) + 1}: translated trace ended early")
    return {
        "schema_version": 1,
        "kind": "recording_translation",
        "events": sum(operations.values()),
        "expected_trace_checked": reference is not None,
        "operations": dict(operations),
        "order_types": dict(instructions),
        "anonymous_new_orders": anonymous,
        "events_without_timestamp": unstamped,
        "trace_sha256": "sha256:" + digest.hexdigest(),
    }
