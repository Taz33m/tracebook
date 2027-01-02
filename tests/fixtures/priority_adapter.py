#!/usr/bin/env python3
"""Test-only builds. Each named defect breaks one rule, and "corrected" breaks none."""

import sys

from tracebook.conformance import Observation, Outcome, ReferenceEngineAdapter, serve_stdio
from tracebook.events import MarketEvent


class Build(ReferenceEngineAdapter):
    def __init__(self, config, defects):
        super().__init__(config, engine_name="priority-example", engine_version=defects)
        self.defects = defects.split("+")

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
        return super().apply(event, index)


if __name__ == "__main__":
    raise SystemExit(serve_stdio(lambda config: Build(config, sys.argv[1])))
