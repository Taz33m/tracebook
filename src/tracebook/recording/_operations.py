"""The normalized command subset of the MarketEvent schema."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Operation:
    required: frozenset[str]
    optional: frozenset[str]
    quantity_mode: str | None = None


_ORDER = frozenset({"symbol", "order_id"})
_TIME = frozenset({"timestamp_ns"})
OPERATIONS = {
    "new": Operation(
        _ORDER | {"order_type", "side", "quantity"}, _TIME | {"price", "owner"}, "initial"
    ),
    "reduce": Operation(_ORDER | {"quantity"}, _TIME, "removed"),
    "replace": Operation(_ORDER, _TIME | {"price", "quantity"}, "remaining"),
    "cancel": Operation(_ORDER, _TIME),
    "clear": Operation(frozenset({"symbol"}), _TIME),
}
