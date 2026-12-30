"""Resolve a native resting book against the identity spaces of one complete recording."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass

from ..conformance.model import canonical_event_jsonl_line
from ..snapshots.columns import Projection
from ..snapshots.read import _NativeOrders
from ._binding import _normalize
from ._identifiers import IdentifierTable
from ._input import RecordingError, Source
from ._output import verify_trace
from ._translate import prepare_translation


@dataclass(frozen=True)
class _Numbering:
    events: int
    tables: dict[str, IdentifierTable]


def _numbering(
    source: Source, mapping: object, *, input_format: str = "jsonl", expect_trace: str | None = None
) -> _Numbering:
    """Build tables only by consuming the same reviewed stream as record translate."""
    events, tables = prepare_translation(source, mapping, input_format)
    with closing(events):
        if not tables:
            raise RecordingError(
                "reconcile requires a reviewed first_seen policy in identifiers. "
                "Use diff directly for numeric snapshots"
            )
        lines = (canonical_event_jsonl_line(event) for _, event in events)
        count = sum(1 for _ in verify_trace(lines, expect_trace))
    return _Numbering(count, tables)


def _projection(
    numbering: _Numbering,
    spec: Projection,
) -> _NativeOrders:
    """Preserve export order and apply the recording policy to each projected ID."""
    fields = spec.fields or {}

    def resolve(item: dict, location: str) -> dict:
        order = item.copy()
        for field in ("order_id", "owner"):
            column = fields.get(field, field)
            table = numbering.tables.get(field)
            if column not in order:
                if field == "owner" and table is None and field not in fields:
                    continue
                raise RecordingError(f"{location}: missing observed {field}")
            try:
                value = order[column]
                order[column] = table.lookup(value) if table else _normalize(field, value)
            except RecordingError as exc:
                raise RecordingError(f"{location}.{field}: {exc}") from None
        return order

    return _NativeOrders(**vars(spec), resolve=resolve)
