#!/usr/bin/env python3
"""Test-only builds. Each named defect breaks one rule, and "corrected" breaks none."""

import sys
from dataclasses import replace

from tracebook.conformance import (
    BookState,
    Observation,
    Outcome,
    ReferenceEngineAdapter,
    serve_stdio,
)
from tracebook.events import MarketEvent


class Build(ReferenceEngineAdapter):
    def __init__(self, config, defects):
        super().__init__(config, engine_name="priority-example", engine_version=defects)
        self.defects = defects.split("+")
        self.traded = False

    def _resting(self, event):
        for book in self.snapshot().books:
            for order in (*book.bids, *book.asks):
                if (book.symbol, order.order_id) == (event.symbol, event.order_id):
                    return order
        return None

    def apply(self, event, index):
        order = self._resting(event) if event.op in self.defects else None
        if order is not None and event.op == "cancel":
            # Confirm the cancellation but leave the order resting.
            book = self.snapshot()
            return Observation(index, Outcome("applied"), (), book.digest(), book.order_count)
        if order is not None:
            left = float(order.remaining_quantity)
            change = dict(symbol=event.symbol, order_id=event.order_id)
            if event.op == "reduce" and event.quantity < left:
                # Cancel and re-enter, so the order wrongly goes to the back of the queue.
                event = MarketEvent("replace", quantity=left - event.quantity, **change)
            elif event.op == "replace" and event.price is None and event.quantity < left:
                # Shrink in place, so the order wrongly keeps its position.
                event = MarketEvent("reduce", quantity=left - event.quantity, **change)
        seen = super().apply(event, index)
        trades = tuple(self._report(trade) for trade in seen.trades)
        if "stale" in self.defects and self.traded:
            trades = tuple(replace(t, price=str(int(t.price) - 1)) for t in trades)
        self.traded = self.traded or bool(trades)
        if "sweep" in self.defects and len(trades) > 16:
            wrong = replace(trades[16], price=str(int(trades[16].price) - 1))
            trades = (*trades[:16], wrong, *trades[17:])
        return replace(seen, trades=trades, state_hash=self.snapshot().digest())

    def _report(self, trade):
        if "price" in self.defects and trade.symbol == "X":
            return replace(trade, price=str(int(trade.price) - 1))
        if "symbol" in self.defects and trade.symbol == "Y":
            return replace(trade, symbol="Z")
        return trade

    def snapshot(self):
        state = super().snapshot()
        if "rename" not in self.defects:
            return state
        return BookState(
            tuple(
                (
                    replace(book, bids=tuple(replace(order, order_id=555) for order in book.bids))
                    if book.symbol == "Y"
                    else book
                )
                for book in state.books
            )
        )


if __name__ == "__main__":
    raise SystemExit(serve_stdio(lambda config: Build(config, sys.argv[1])))
