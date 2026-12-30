"""Synthetic control for one-sided limit insertions only. No matching engine."""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Iterator

from tracebook.conformance import BookSnapshot, ConformanceConfig, EngineMetadata, serve_stdio
from tracebook.core.order import OrderSide, OrderType
from tracebook.events import MarketEvent
from tracebook.scaffold.runtime import Binding, Result, applied


class Control(Binding):
    metadata = EngineMetadata("Synthetic one-sided reader", "1", "Python")

    def __init__(
        self,
        config: ConformanceConfig,
        *,
        levels: int | None = None,
        orders: int | None = None,
        side: str | None = None,
    ):
        super().__init__(config)
        self.levels = levels
        self.orders = orders
        self.side = side
        self.live: dict[float, list[MarketEvent]] = defaultdict(list)
        self.market: tuple[str, OrderSide] | None = None

    def submit(self, event: MarketEvent) -> Result:
        if event.order_type != OrderType.LIMIT or event.price is None or event.side is None:
            raise ValueError("the control requires priced limits")
        if self.market and self.market != (event.symbol, event.side):
            raise ValueError("use one symbol and one side per control instance")
        self.market = (event.symbol, event.side)
        self.live[event.price].append(event)
        return applied()

    def books(self) -> Iterator[BookSnapshot]:
        if not self.market:
            return
        symbol, side = self.market
        buy = side == OrderSide.BUY
        constrained = self.side in (None, side.name)
        prices = sorted(self.live, reverse=buy)
        rows = []
        for price in prices[: self.levels if constrained else None]:
            for event in self.live[price][: self.orders if constrained else None]:
                if event.order_id is None or event.quantity is None:
                    raise ValueError("expected a limit with an ID and quantity")
                rows.append(
                    self.resting(event.order_id, event.owner, str(price), str(event.quantity))
                )
        yield BookSnapshot(symbol, tuple(rows) if buy else (), () if buy else tuple(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int)
    parser.add_argument("--orders", type=int)
    parser.add_argument("--side", choices=("BUY", "SELL"))
    args = parser.parse_args()
    raise SystemExit(serve_stdio(lambda config: Control(config, **vars(args))))
