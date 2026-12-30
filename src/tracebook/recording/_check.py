"""Check a reviewed mapping against a full recording without exporting commands."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from ..conformance.model import canonical_event_jsonl_line
from ..core.order import NO_OWNER
from ._input import Source
from ._translate import translate_recording


def check_recording(source: Source, mapping: object) -> dict[str, Any]:
    """Return translation coverage and the canonical trace hash, without running an engine."""
    digest = hashlib.sha256()
    operations: Counter[str] = Counter()
    instructions: Counter[str] = Counter()
    anonymous = unstamped = 0
    for event in translate_recording(source, mapping):
        digest.update(canonical_event_jsonl_line(event))
        operations[event.op] += 1
        if event.op == "new":
            instructions[event.order_type.name] += 1
            anonymous += event.owner == NO_OWNER
        unstamped += event.timestamp_ns is None
    return {
        "schema_version": 1,
        "kind": "recording_translation",
        "events": sum(operations.values()),
        "operations": dict(operations),
        "order_types": dict(instructions),
        "anonymous_new_orders": anonymous,
        "events_without_timestamp": unstamped,
        "trace_sha256": "sha256:" + digest.hexdigest(),
    }
