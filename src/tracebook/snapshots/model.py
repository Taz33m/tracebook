"""An observed book, in priority order within each price."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .numbers import UNIT, scaled_units

Key = tuple[str, str, int]


def label(value: object, path: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value or not value.isprintable():
        raise ValueError(f"{path}: expected a nonempty printable name")
    return value


def identifier(value: object, path: str) -> str:
    return label(str(value) if type(value) is int else value, path)


@dataclass(frozen=True)
class Row:
    key: Key
    quantity: int
    order_id: str | None = None
    owner: str | None = None


def row(
    symbol: object,
    side: object,
    price: object,
    quantity: object,
    location: str,
    *,
    price_unit: int = UNIT,
    quantity_unit: int = UNIT,
    **details: object,
) -> Row:
    name = label(symbol, f"{location}.symbol")
    direction = {"buy": "bid", "sell": "ask", "bid": "bid", "ask": "ask"}.get(str(side).lower())
    if direction is None:
        raise ValueError(f"{location}.side: expected buy/sell or bid/ask")
    key = (name, direction, scaled_units(price, f"{location}.price", price_unit))
    oid = identifier(details["order_id"], f"{location}.order_id") if "order_id" in details else None
    owner = identifier(details["owner"], f"{location}.owner") if "owner" in details else None
    if owner is not None and oid is None:
        raise ValueError(f"{location}: owner requires order_id")
    return Row(key, scaled_units(quantity, f"{location}.quantity", quantity_unit), oid, owner)


@dataclass(frozen=True)
class Snapshot:
    levels: dict[Key, tuple[Row, ...]]
    has_ids: bool | None
    symbols: frozenset[str]
    owners: bool | None
    checkpoint: int | None = None


def collect(rows: Iterable[Row], symbols: Iterable[str] = ()) -> Snapshot:
    queues: dict[Key, list[Row]] = {}
    seen: set[tuple[str, str]] = set()
    has_ids = None
    owners = None
    for item in rows:
        if owners is not None and (item.owner is not None) != owners:
            raise ValueError("owner must appear on every order or none")
        owners = item.owner is not None
        if has_ids is not None and (item.order_id is not None) != has_ids:
            raise ValueError("order_id must appear on every order or none")
        has_ids = item.order_id is not None
        if item.order_id is not None:
            order = (item.key[0], item.order_id)
            if order in seen:
                raise ValueError(f"duplicate order_id {item.order_id!r} in {order[0]!r}")
            seen.add(order)
        queues.setdefault(item.key, []).append(item)
    return Snapshot(
        {key: tuple(rows_at_price) for key, rows_at_price in queues.items()},
        has_ids,
        frozenset(symbols).union(k[0] for k in queues),
        owners,
    )
