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
        self.sources = {}
        self.native = {}
        self.serial = 0

    def _book(self, symbol):
        if symbol not in self.markets:
            self.markets[symbol] = Orderbook(ticker="san", resilience=0)
            self.sources[symbol] = {}
            self.native[symbol] = {}
        return self.markets[symbol]

    def _active(self, event):
        try:
            uid = self.native[event.symbol][event.order_id]
            order = self.markets[event.symbol].get(uid)
            return order if order["active"] else None
        except KeyError:
            return None

    def _retire(self, symbol, uid):
        if not self.markets[symbol].get(uid)["active"]:
            source, _ = self.sources[symbol].pop(uid)
            del self.native[symbol][source]

    def submit(self, event):
        if self._active(event):
            return rejected("DUPLICATE_ORDER_ID")
        if event.order_type != OrderType.LIMIT:
            raise ValueError("only FIFO limit orders are supported")
        book = self._book(event.symbol)
        if event.price <= 0 or event.quantity <= FIFO_DUST:
            return rejected("INVALID_ORDER")
        # Trade arrays store native IDs as floats. Keep client IDs out of those arrays.
        self.serial += 1
        if self.serial >= 2**53:
            raise OverflowError("native trade ID range exhausted")
        self.sources[event.symbol][self.serial] = (event.order_id, event.owner)
        self.native[event.symbol][event.order_id] = self.serial
        return self._send(book, event, event.side == OrderSide.BUY, event.price, event.quantity)

    def _send(self, book, event, buy, price, quantity):
        first = book.ntrds
        stamp = datetime(1970, 1, 1) + timedelta(microseconds=(event.timestamp_ns or 0) // 1000)
        uid = self.native[event.symbol][event.order_id]
        book.send(buy, quantity, price, uid, timestamp=stamp)
        pairs = self.sources[event.symbol]
        touched = {uid}
        tape = book.trades
        fills = []
        for n in range(first, book.ntrds):
            a, b = int(tape["agg_ord"][n]), int(tape["pas_ord"][n])
            touched.update((a, b))
            a, b = pairs[a][0], pairs[b][0]
            buyer, seller = (a, b) if tape["buy_init"][n] else (b, a)
            fills.append(self.fill(event.symbol, buyer, seller, tape["price"][n], tape["vol"][n]))
        for native_id in touched:
            self._retire(event.symbol, native_id)
        return applied(*fills)

    def cancel(self, event):
        if not self._active(event):
            return rejected("ORDER_NOT_ACTIVE")
        uid = self.native[event.symbol][event.order_id]
        self.markets[event.symbol].cancel(uid)
        self._retire(event.symbol, uid)
        return applied()

    def reduce(self, event):
        if not self._active(event):
            return rejected("ORDER_NOT_ACTIVE")
        uid = self.native[event.symbol][event.order_id]
        self.markets[event.symbol].modif(uid, event.quantity)
        self._retire(event.symbol, uid)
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
        book.cancel(old["uid"])
        return self._send(book, event, old["is_buy"], price, qty)

    def clear(self, event):
        self._book(event.symbol).reset_ob(reset_all=True)
        self.native[event.symbol].clear()
        self.sources[event.symbol].clear()
        return applied()

    def _side(self, symbol, side):
        level = side.head_pricelevel
        while level is not None:
            order = level.head_order
            while order is not None:
                source, owner = self.sources[symbol][order.uid]
                yield self.resting(source, owner, order.price, order.leavesqty)
                order = order.next
            level = level.next

    def books(self):
        for symbol, book in self.markets.items():
            yield BookSnapshot(
                symbol, tuple(self._side(symbol, book._bids)), tuple(self._side(symbol, book._asks))
            )


if __name__ == "__main__":
    raise SystemExit(serve_stdio(Engine))
