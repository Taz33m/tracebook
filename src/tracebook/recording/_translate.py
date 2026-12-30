"""Convert reviewed native commands to validated replay events in source order."""

from __future__ import annotations

from typing import Any, Iterator

from ..events import MarketEvent, MarketReplayError
from ._fields import MISSING, label, lookup, split_path
from ._input import RecordingError, Source
from ._mapping import Variant, compile_mapping
from ._source import commands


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


def _columns(selector: str, variants: dict[str | int, Variant]) -> list[str]:
    paths = {selector}
    for variant in variants.values():
        paths.update(link.path for link in variant.fields.values() if link.path is not None)
    names = []
    for path in sorted(paths):
        keys = split_path(path)
        if len(keys) != 1:
            raise RecordingError(f"CSV needs a single column at {path}; escape literal / as ~1")
        names.append(keys[0])
    return names


def _translate(
    source: Source, selector: str, variants: dict[str | int, Variant], input_format: str
) -> Iterator[tuple[int, MarketEvent]]:
    columns = _columns(selector, variants) if input_format == "csv" else []
    for number, row in commands(source, input_format, csv_columns=columns):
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
        yield number, event


def located_events(
    source: Source, mapping: object, input_format: str
) -> Iterator[tuple[int, MarketEvent]]:
    return _translate(source, *compile_mapping(mapping), input_format)


def translate_recording(
    source: Source, mapping: object, *, input_format: str = "jsonl"
) -> Iterator[MarketEvent]:
    """Check the entire mapping first, then lazily translate one event per command."""
    return (event for _, event in located_events(source, mapping, input_format))
