"""Check a reviewed mapping against a full recording without exporting commands."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any, Iterable

from ..conformance.model import canonical_event_jsonl_line
from ..core.order import NO_OWNER
from ..events import MarketEvent
from ._input import RecordingError, Source
from ._translate import located_events


def check_recording(
    source: Source,
    mapping: object,
    *,
    input_format: str = "jsonl",
    expected: Iterable[MarketEvent] | None = None,
) -> dict[str, Any]:
    """Return translation coverage and the canonical trace hash, without running an engine."""
    digest = hashlib.sha256()
    operations: Counter[str] = Counter()
    instructions: Counter[str] = Counter()
    anonymous = unstamped = 0
    reference = iter(expected) if expected is not None else None
    for index, (number, event) in enumerate(located_events(source, mapping, input_format), 1):
        if reference is not None:
            match = next(reference, None)
            if match is None:
                raise RecordingError(
                    f"event {index}: translated trace exceeds expected length at line {number}"
                )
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
