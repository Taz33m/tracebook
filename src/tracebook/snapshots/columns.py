"""Declarative projection of book exports, without changing the source."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .model import label
from .numbers import UNIT, display, units

FIELDS = {"symbol", "side", "price", "quantity", "order_id", "owner"}
OPTIONS = {
    "price_keys",
    "book",
    "fields",
    "price_unit",
    "quantity_unit",
    "rows",
    "symbol_field",
    "null_rows_empty",
    "side_values",
}


def columns(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError("expected a nonempty JSON column mapping")
    unknown = set(value) - FIELDS
    if unknown:
        raise ValueError(f"unknown column mapping {sorted(unknown)!r}")
    names = {k: label(v, k) for k, v in value.items()}
    targets = [names.get(k, k) for k in FIELDS]
    if len(set(targets)) != len(targets) or (
        "quantity" not in names and "remaining_quantity" in targets
    ):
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
        return "remaining_quantity"
    return "quantity"


def project(
    record: object, mapping: dict[str, str] | None, loc: str, *, nested: bool = False
) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"{loc}: expected a row object")
    if nested and ("symbol" in record or "side" in record):
        raise ValueError(f"{loc}: nested orders inherit symbol and side from their book")
    if {"bids", "asks", "books"}.intersection(record):
        raise ValueError(f"{loc}: a price or order row cannot also contain a book")
    mapping = mapping or {}
    aggregate = isinstance(record.get("orders"), list)
    if aggregate and "quantity" not in mapping:
        raise ValueError(f"{loc}: map the aggregate quantity explicitly to ignore nested orders")
    output = {}
    for field in sorted(FIELDS - {"symbol", "side"} if nested else FIELDS):
        column = mapping.get(field, field)
        if field == "quantity":
            column = quantity_column(record, mapping, loc)
        if column in record:
            output[field] = record[column]
        elif field not in ("order_id", "owner") or field in mapping:
            raise ValueError(f"{loc}: missing source column {column!r} for {field}")
    if aggregate and {"order_id", "owner"}.intersection(output):
        raise ValueError(f"{loc}: a level containing orders cannot also be a single order")
    return output


@dataclass(frozen=True)
class Projection:
    fields: dict[str, str] | None = None
    price_unit: int = UNIT
    quantity_unit: int = UNIT
    price_keys: bool = False
    book: str | None = None
    rows: str | None = None
    symbol_field: str | None = None
    null_rows_empty: bool = False
    side_values: dict[str, str] | None = None

    def to_dict(self) -> dict:
        """Serialize effective map options without exposing paths or decimal objects."""
        result: dict = {}
        for name in ("fields", "side_values", "book", "rows", "symbol_field"):
            value = getattr(self, name)
            if value is not None:
                result[name] = value
        if self.price_keys:
            result["price_keys"] = True
        if self.null_rows_empty:
            result["null_rows_empty"] = True
        if self.price_unit != UNIT:
            result["price_unit"] = display(self.price_unit)
        if self.quantity_unit != UNIT:
            result["quantity_unit"] = display(self.quantity_unit)
        return result


def _side_values(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("side_values must map source codes to bid or ask")
    sides = {label(key, "side code"): label(side, "side_values") for key, side in value.items()}
    if set(sides.values()) != {"bid", "ask"}:
        raise ValueError("side_values must cover both bid and ask")
    defaults = {"bid": "bid", "buy": "bid", "ask": "ask", "sell": "ask"}
    if any(defaults.get(key.lower(), side) != side for key, side in sides.items()):
        raise ValueError("side_values cannot reverse a canonical side")
    return sides


def projection(value: object) -> Projection:
    """Keep ordinary column maps valid. Options use a separate object shape."""
    if not isinstance(value, dict) or not value:
        raise ValueError("expected a nonempty JSON mapping")
    if FIELDS.intersection(value):
        if OPTIONS.intersection(value):
            raise ValueError("put all column names under 'fields' when using map options")
        return Projection(columns(value))
    unknown = set(value) - OPTIONS
    if unknown:
        raise ValueError(f"unknown mapping options {sorted(unknown)!r}")
    book = label(value["book"], "book") if "book" in value else None
    rows = label(value["rows"], "rows") if "rows" in value else None
    fields = columns(value["fields"]) if "fields" in value else None
    keyed = value.get("price_keys", False)
    if not isinstance(keyed, bool):
        raise ValueError("price_keys must be a boolean")
    if keyed and (rows or {"order_id", "owner"}.intersection(fields or {})):
        raise ValueError("price_keys supports only aggregate depth in bids and asks")
    if book and rows:
        raise ValueError("choose either book or rows in a mapping")
    if book and book in {"bids", "asks", "books", "orders", "Orders", "symbol", "Symbol"}:
        raise ValueError("book must select a separate bid and ask object")
    market = label(value["symbol_field"], "symbol_field") if "symbol_field" in value else None
    nullable = value.get("null_rows_empty", False)
    if not isinstance(nullable, bool) or ("null_rows_empty" in value and not market):
        raise ValueError("null_rows_empty requires a boolean and a symbol_field")
    if market and not rows:
        raise ValueError("symbol_field requires rows")
    if rows and rows in {"bids", "asks", "books", "symbol", "Symbol", "price", "side", market}:
        raise ValueError("rows must name a distinct array of flat orders")
    return Projection(
        side_values=_side_values(value["side_values"]) if "side_values" in value else None,
        book=book,
        rows=rows,
        null_rows_empty=nullable,
        symbol_field=market,
        fields=fields,
        price_keys=keyed,
        price_unit=units(value.get("price_unit", 1), "price_unit"),
        quantity_unit=units(value.get("quantity_unit", 1), "quantity_unit"),
    )


def as_projection(value: Mapping[str, object] | Projection | None) -> Projection:
    if value is None:
        return Projection()
    if isinstance(value, Projection):
        return value
    return projection(dict(value))
