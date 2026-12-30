"""Compile the reviewed, declarative subset of a native mapping."""

from __future__ import annotations

from dataclasses import dataclass

from ._binding import Binding, bind
from ._fields import FieldPath, csv_column, label
from ._identifiers import identifier_fields
from ._input import RecordingError
from ._inspect import MAX_VARIANTS
from ._operations import OPERATIONS
from ._source import CSV_DELIMITERS, INPUT_FORMATS


@dataclass(frozen=True)
class Variant:
    op: str
    fields: dict[str, Binding]


def _object(item: object, keys: set[str]) -> dict:
    if not isinstance(item, dict):
        raise RecordingError("expected an object")
    for key in item:
        if key not in keys:
            raise RecordingError(f"unexpected key {key!r}; allowed: {', '.join(sorted(keys))}")
    return item


def _variant(item: dict) -> Variant:
    op = item.get("op")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise RecordingError(f"choose op from {', '.join(OPERATIONS)}")
    operation = OPERATIONS[op]
    fields = _object(item.get("fields"), set(operation.required | operation.optional))
    missing = sorted(operation.required - fields.keys())
    if missing:
        raise RecordingError(f"{op} requires fields {', '.join(missing)}")
    if op == "replace" and not {"price", "quantity"} & fields.keys():
        raise RecordingError("replace requires price and/or quantity")
    mode = operation.quantity_mode if "quantity" in fields else None
    if item.get("quantity_mode") != mode:
        expected = repr(mode) if mode else "null"
        raise RecordingError(f"{op} requires quantity_mode {expected}")
    bindings = {}
    sources: dict[FieldPath, str] = {}
    for field, path in fields.items():
        try:
            binding = bind(field, path)
            bindings[field] = binding
            if binding.path is not None:
                if binding.path in sources:
                    raise RecordingError(
                        f"source {binding.path} is already mapped to fields.{sources[binding.path]}"
                    )
                sources[binding.path] = field
            if binding.optional and field not in operation.optional:
                raise RecordingError(f"{op} requires this field on every row")
        except RecordingError as exc:
            raise RecordingError(f"fields.{field}: {exc}") from None
    if op == "new" and "price" not in fields:
        order_type = bindings["order_type"]
        if order_type.constant not in {None, "MARKET"} or (
            order_type.codes and set(order_type.codes.values()) != {"MARKET"}
        ):
            raise RecordingError("non-market orders require a price")
    return Variant(op, bindings)


@dataclass(frozen=True)
class Plan:
    selector: FieldPath
    variants: dict[str | int, Variant]
    input_format: str
    columns: tuple[str, ...]
    identifiers: tuple[str, ...]


def _csv_columns(code: str | int, variant: Variant) -> set[str]:
    if not isinstance(code, str):
        raise RecordingError("CSV operation codes must be strings, including numeric spellings")
    columns: set[str] = set()
    for field, link in variant.fields.items():
        if link.codes and any(not isinstance(key, str) for key in link.codes):
            raise RecordingError(f"fields.{field}: CSV lookup codes must be strings")
        if link.path is not None:
            columns.add(csv_column(link.path))
    return columns


def compile_mapping(mapping: object, input_format: str) -> Plan:
    if input_format not in INPUT_FORMATS:
        raise RecordingError("input_format must be jsonl, csv or csv-semicolon")
    data = _object(
        mapping,
        {
            "schema_version",
            "reviewed",
            "operation_field",
            "variants",
            "observations",
            "identifiers",
        },
    )
    version = data.get("schema_version")
    if type(version) is not int or version != 1:
        raise RecordingError("expected mapping schema_version 1")
    if data.get("reviewed") is not True:
        raise RecordingError("review every variant and set reviewed to true before translating")
    operation_field = data.get("operation_field")
    if not isinstance(operation_field, str):
        raise RecordingError("select operation_field; inspect again with --operation-field")
    selector = FieldPath(operation_field)
    columns = {csv_column(selector)} if input_format in CSV_DELIMITERS else set()
    identifiers = identifier_fields(data["identifiers"]) if "identifiers" in data else ()
    unused = set(identifiers)
    items = data.get("variants")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_VARIANTS:
        raise RecordingError(f"expected 1 to {MAX_VARIANTS} variants")
    variants: dict[str | int, Variant] = {}
    for i, raw in enumerate(items):
        try:
            item = _object(raw, {"value", "op", "fields", "quantity_mode", "observations"})
            code = label(item.get("value"))
            if code in variants:
                raise RecordingError("duplicate operation code")
            variants[code] = _variant(item)
            for field in identifiers:
                link = variants[code].fields.get(field)
                if link is None:
                    continue
                if link.path is None:
                    raise RecordingError(f"fields.{field}: first_seen cannot use a constant")
                if link.path == selector:
                    raise RecordingError(f"fields.{field}: first_seen cannot use operation_field")
                unused.discard(field)
            if input_format in CSV_DELIMITERS:
                columns.update(_csv_columns(code, variants[code]))
        except RecordingError as exc:
            raise RecordingError(f"variants[{i}]: {exc}") from None
    if unused:
        raise RecordingError(f"identifiers.{min(unused)} has no mapped field in any variant")
    return Plan(selector, variants, input_format, tuple(sorted(columns)), identifiers)


def validate_mapping(mapping: object, *, input_format: str = "jsonl") -> None:
    """Raise RecordingError unless all variants have explicit supported semantics."""
    compile_mapping(mapping, input_format)
