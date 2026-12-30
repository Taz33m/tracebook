"""Independent single-side workloads. One accepted order adds one unit of depth."""

from __future__ import annotations

from dataclasses import dataclass

from ...core.order import OrderSide
from ...events import MarketEvent

DEFAULT = 16
MAXIMUM = 256


@dataclass(frozen=True)
class Case:
    side: OrderSide
    dimension: str
    limit: int

    @property
    def queue(self) -> str:
        return "bids" if self.side == OrderSide.BUY else "asks"

    @property
    def name(self) -> str:
        return f"{self.queue}-{self.dimension}"

    def events(self) -> tuple[MarketEvent, ...]:
        # Each new level becomes the best price. A truncated view drops an
        # older order. At a single price a FIFO view drops a newer order.
        step = 0.25 if self.side == OrderSide.BUY else -0.25
        return tuple(
            MarketEvent(
                op="new",
                side=self.side,
                symbol="DEPTH",
                order_id=1000 - offset,
                owner=offset + 1,
                price=100 + (step * offset if self.dimension == "levels" else 0),
                quantity=1,
            )
            for offset in range(self.limit)
        )


def plan(levels: int, orders: int) -> tuple[Case, ...]:
    for name, limit in (("levels", levels), ("orders", orders)):
        if type(limit) is not int or not 1 <= limit <= MAXIMUM:
            raise ValueError(f"{name} must be an integer between 1 and {MAXIMUM}")
    return tuple(
        Case(side, dimension, size)
        for dimension, size in (("levels", levels), ("orders", orders))
        for side in (OrderSide.BUY, OrderSide.SELL)
    )
