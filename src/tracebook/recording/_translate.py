"""Convert reviewed native commands to validated replay events in source order."""

from __future__ import annotations

from typing import Any, Generator, Iterator

from ..events import MarketEvent, MarketReplayError
from ._fields import MISSING, label, lookup
from ._identifiers import IdentifierTable
from ._input import RecordingError, Source
from ._mapping import Plan, Variant, compile_mapping
from ._source import commands


def _event(
    row: dict[str, Any], variant: Variant, identifiers: dict[str, IdentifierTable]
) -> MarketEvent:
    data: dict[str, Any] = {"op": variant.op}
    for field, binding in variant.fields.items():
        try:
            value = binding.read(row, identifiers)
            if value is not MISSING:
                data[field] = value
        except RecordingError as exc:
            raise RecordingError(f"{variant.op}.{field} ({binding.path}): {exc}") from None
    try:
        return MarketEvent.from_mapping(data)
    except MarketReplayError as exc:
        raise RecordingError(f"{variant.op}: {exc}") from None


def _translate(
    source: Source, plan: Plan, identifiers: dict[str, IdentifierTable]
) -> Generator[tuple[int, MarketEvent], None, None]:
    selector, variants = plan.selector, plan.variants
    for number, row in commands(source, plan.input_format, csv_columns=plan.columns):
        try:
            try:
                code = label(lookup(row, selector))
            except RecordingError as exc:
                raise RecordingError(f"operation field {selector}: {exc}") from None
            if code not in variants:
                raise RecordingError(
                    f"unmapped operation at {selector}; inspect and review the new variant"
                )
            event = _event(row, variants[code], identifiers)
        except RecordingError as exc:
            raise RecordingError(f"line {number}: {exc}") from None
        yield number, event


def prepare_translation(
    source: Source, mapping: object, input_format: str
) -> tuple[Generator[tuple[int, MarketEvent], None, None], dict[str, IdentifierTable]]:
    """Keep fresh identifier tables with a single invocation, separate from reusable rules."""
    plan = compile_mapping(mapping, input_format)
    tables = {field: IdentifierTable() for field in plan.identifiers}
    return _translate(source, plan, tables), tables


def translate_recording(
    source: Source, mapping: object, *, input_format: str = "jsonl"
) -> Iterator[MarketEvent]:
    """Check the entire mapping first, then lazily translate one event per command."""
    events, _ = prepare_translation(source, mapping, input_format)
    return (event for _, event in events)
