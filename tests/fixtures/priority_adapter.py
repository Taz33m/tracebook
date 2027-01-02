#!/usr/bin/env python3
"""Test-only builds. Each named defect breaks one rule, and "corrected" breaks none."""

import sys
from dataclasses import replace
from decimal import Decimal

from tracebook.conformance import (
    BookState,
    Observation,
    Outcome,
    ReferenceEngineAdapter,
    serve_stdio,
)
from tracebook.conformance.model import canonical_decimal
from tracebook.events import MarketEvent


def doubled(trade):
    """A wrong price that is valid at any tick size."""
    return replace(trade, price=canonical_decimal(Decimal(trade.price) * 2))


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
            trades = tuple(map(doubled, trades))
        self.traded = self.traded or bool(trades)
        if "sweep" in self.defects and len(trades) > 16:
            trades = (*trades[:16], doubled(trades[16]), *trades[17:])
        return replace(seen, trades=trades, state_hash=self.snapshot().digest())

    def _report(self, trade):
        if "price" in self.defects and trade.symbol == "X":
            return doubled(trade)
        if "symbol" in self.defects and trade.symbol == "Y":
            return replace(trade, symbol="Z")
        return trade

    def snapshot(self):
        state = super().snapshot()
        if "rename" not in self.defects:
            return state
        return BookState(tuple(map(self._rename, state.books)))

    def _rename(self, book):
        if book.symbol != "Y" or not book.bids:
            return book
        return replace(book, bids=(replace(book.bids[0], order_id=555), *book.bids[1:]))


if __name__ == "__main__":
    raise SystemExit(serve_stdio(lambda config: Build(config, sys.argv[1])))
