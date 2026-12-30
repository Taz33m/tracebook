"""FIFO limit binding for Surbeivol/PythonMatchingEngine at f94150294a85."""

from datetime import datetime, timedelta

from marketsimulator.orderbook import Orderbook

from tracebook.conformance.model import BookSnapshot, EngineMetadata
from tracebook.conformance.protocol import serve_stdio
from tracebook.core.order import OrderSide, OrderType, SelfTradePolicy
from tracebook.core.quantity import FIFO_DUST
from tracebook.scaffold.runtime import Binding, applied, rejected


class Engine(Binding):
    metadata = EngineMetadata("PythonMatchingEngine", "f94150294a85", "Python")

    def __init__(self, config):
        super().__init__(config)
        if config.matching_algorithm != "fifo" or config.self_trade_policy != SelfTradePolicy.NONE:
            raise ValueError("this binding requires FIFO without self-trade prevention")
        self.markets = {}
        self.owners = {}

    def _book(self, symbol):
        if symbol not in self.markets:
            self.markets[symbol] = Orderbook(ticker="san", resilience=0)
            self.owners[symbol] = {}
        return self.markets[symbol]

    def _active(self, event):
        try:
            order = self.markets[event.symbol].get(event.order_id)
            return order if order["active"] else None
        except KeyError:
            return None

    def submit(self, event):
        if self._active(event):
            return rejected("DUPLICATE_ORDER_ID")
        if event.order_type != OrderType.LIMIT:
            raise ValueError("only FIFO limit orders are supported")
        if not 0 < event.order_id <= 2**53 - 1:
            raise ValueError("native trade arrays require exact binary64 IDs")
        book = self._book(event.symbol)
        if event.price <= 0 or event.quantity <= FIFO_DUST:
            return rejected("INVALID_ORDER")
        self.owners[event.symbol][event.order_id] = event.owner
        return self._send(book, event, event.side == OrderSide.BUY, event.price, event.quantity)

    def _send(self, book, event, buy, price, quantity):
        first = book.ntrds
        stamp = datetime(1970, 1, 1) + timedelta(microseconds=(event.timestamp_ns or 0) // 1000)
        book.send(buy, quantity, price, event.order_id, timestamp=stamp)
        tape = book.trades
        fills = []
        for n in range(first, book.ntrds):
            a, b = int(tape["agg_ord"][n]), int(tape["pas_ord"][n])
            buyer, seller = (a, b) if tape["buy_init"][n] else (b, a)
            fills.append(self.fill(event.symbol, buyer, seller, tape["price"][n], tape["vol"][n]))
        return applied(*fills)

    def cancel(self, event):
        if not self._active(event):
            return rejected("ORDER_NOT_ACTIVE")
        self.markets[event.symbol].cancel(event.order_id)
        return applied()

    def reduce(self, event):
        if not self._active(event):
            return rejected("ORDER_NOT_ACTIVE")
        self.markets[event.symbol].modif(event.order_id, event.quantity)
        return applied()

    def replace(self, event):
        old = self._active(event)
        if not old:
            return rejected("ORDER_NOT_ACTIVE")
        price = old["price"] if event.price is None else event.price
        qty = old["leavesqty"] if event.quantity is None else event.quantity
        if price <= 0 or qty <= FIFO_DUST:
            return rejected("INVALID_REPLACEMENT")
        book = self.markets[event.symbol]
        book.cancel(event.order_id)
        return self._send(book, event, old["is_buy"], price, qty)

    def clear(self, event):
        self._book(event.symbol).reset_ob(reset_all=True)
        self.owners[event.symbol].clear()
        return applied()

    def _side(self, symbol, side):
        level = side.head_pricelevel
        while level is not None:
            order = level.head_order
            while order is not None:
                yield self.resting(
                    order.uid, self.owners[symbol][order.uid], order.price, order.leavesqty
                )
                order = order.next
            level = level.next

    def books(self):
        for symbol, book in self.markets.items():
            yield BookSnapshot(
                symbol, tuple(self._side(symbol, book._bids)), tuple(self._side(symbol, book._asks))
            )


if __name__ == "__main__":
    raise SystemExit(serve_stdio(Engine))
