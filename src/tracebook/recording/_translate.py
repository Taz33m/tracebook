"""Convert reviewed native commands to validated replay events in source order."""

from __future__ import annotations

from typing import Any, Iterator

from ..events import MarketEvent, MarketReplayError
from ._fields import MISSING, label, lookup
from ._input import RecordingError, Source, records
from ._mapping import Variant, compile_mapping


def _event(row: dict[str, Any], variant: Variant) -> MarketEvent:
    data: dict[str, Any] = {"op": variant.op}
    for field, binding in variant.fields.items():
        try:
            value = binding.read(row)
            if value is not MISSING:
                data[field] = value
        except RecordingError as exc:
            raise RecordingError(f"{variant.op}.{field} ({binding.path}): {exc}") from None
    try:
        return MarketEvent.from_mapping(data)
    except MarketReplayError as exc:
        raise RecordingError(f"{variant.op}: {exc}") from None


def _translate(
    source: Source, selector: str, variants: dict[str | int, Variant]
) -> Iterator[MarketEvent]:
    for number, row in records(source):
        try:
            try:
                code = label(lookup(row, selector))
            except RecordingError as exc:
                raise RecordingError(f"operation field {selector}: {exc}") from None
            if code not in variants:
                raise RecordingError(
                    f"unmapped operation at {selector}; inspect and review the new variant"
                )
            event = _event(row, variants[code])
        except RecordingError as exc:
            raise RecordingError(f"line {number}: {exc}") from None
        yield event


def translate_recording(source: Source, mapping: object) -> Iterator[MarketEvent]:
    """Check the entire mapping first, then lazily translate one event per command."""
    return _translate(source, *compile_mapping(mapping))
