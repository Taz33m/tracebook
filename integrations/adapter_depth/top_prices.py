"""Select visible prices with PythonMatchingEngine's top_bidpx and top_askpx."""

from __future__ import annotations

import argparse
import math

from integrations.scaffold_python.engine import Engine
from tracebook.conformance import EngineMetadata, serve_stdio


class TopPrices(Engine):
    """Use exactly the same submission and ID translation as the uncapped binding."""

    def __init__(self, config, levels):
        super().__init__(config)
        if not 1 <= levels <= 256:
            raise ValueError("choose 1 through 256 visible levels")
        self.levels = levels
        self.metadata = EngineMetadata(
            f"PythonMatchingEngine (top {levels} prices)", Engine.metadata.version, "Python"
        )

    def _side(self, symbol, side):
        book = self.markets[symbol]
        prices = book.top_bidpx if side is book._bids else book.top_askpx
        for price in prices(self.levels):
            if math.isnan(price):
                continue  # The native API pads a short ladder with NaN.
            order = side.pricelevel(price).head_order
            while order is not None:
                source, owner = self.sources[symbol][order.uid]
                yield self.resting(source, owner, order.price, order.leavesqty)
                order = order.next


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", required=True, type=int)
    args = parser.parse_args()
    raise SystemExit(serve_stdio(lambda config: TopPrices(config, args.levels)))
