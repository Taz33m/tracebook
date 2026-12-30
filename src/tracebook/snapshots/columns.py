"""Declarative projection of flat exports, without changing the source."""

from __future__ import annotations

from .model import label

FIELDS = {"symbol", "side", "price", "quantity", "order_id", "owner"}


def columns(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError("expected a nonempty JSON column mapping")
    unknown = set(value) - FIELDS
    if unknown:
        raise ValueError(f"unknown column mapping {sorted(unknown)!r}")
    names = {k: label(v, k) for k, v in value.items()}
    targets = [names.get(k, k) for k in FIELDS]
    if len(set(targets)) != len(targets):
        raise ValueError("a source column cannot represent two fields")
    return names


def quantity_column(record: dict, mapping: dict[str, str], loc: str) -> str:
    if "quantity" in mapping:
        return mapping["quantity"]
    if "remaining_qty" in record:
        # Native orders can carry the submitted quantity alongside an open
        # amount. Never silently use the submitted size after a partial fill.
        raise ValueError(f"{loc}: map quantity explicitly when remaining_qty is present")
    if "remaining_quantity" in record:
        if "remaining_quantity" in mapping.values():
            raise ValueError(f"{loc}: remaining_quantity mapped twice")
        return "remaining_quantity"
    return "quantity"


def project(record: object, mapping: dict[str, str] | None, loc: str) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"{loc}: expected a row object")
    if mapping is None:
        quantity_column(record, {}, loc)
        return record
    output = {}
    for field in sorted(FIELDS):
        column = mapping.get(field, field)
        if field == "quantity":
            column = quantity_column(record, mapping, loc)
        if column in record:
            output[field] = record[column]
        elif field not in ("order_id", "owner") or field in mapping:
            raise ValueError(f"{loc}: missing source column {column!r} for {field}")
    return output
