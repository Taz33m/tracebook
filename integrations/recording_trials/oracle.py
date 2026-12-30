"""Ground truth comes from native gateway calls, independently of the field mapping."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterator

from tracebook.events import MarketEvent

from .sessions import Session

MIDNIGHT = datetime(2019, 5, 23)


class Dispatch:
    """Forward each native request while observing the arguments the matcher receives."""

    def __init__(self, book: Any) -> None:
        self.book = book
        self.pending: dict | None = None

    def _observe(self, op: str, uid: int, **fields: Any) -> None:
        if self.pending is not None:
            raise ValueError("upstream issued multiple commands for one input row")
        self.pending = {"op": op, "order_id": uid, **fields}

    def send(self, **request: Any) -> None:
        if request["is_mine"] or not isinstance(request["is_buy"], bool):
            raise ValueError("expected a historical command with an explicit boolean side")
        self._observe(
            "new",
            request["uid"],
            side="BUY" if request["is_buy"] else "SELL",
            order_type="LIMIT",
            quantity=request["qty"],
            price=request["price"],
        )
        self.book.send(**request)

    def modif(self, uid: int, qty_down: int) -> None:
        self._observe("reduce", uid, quantity=qty_down)
        self.book.modif(uid=uid, qty_down=qty_down)

    def cancel(self, uid: int) -> None:
        self._observe("cancel", uid)
        self.book.cancel(uid=uid)

    def take(self, symbol: str, elapsed_ns: int) -> MarketEvent:
        if self.pending is None:
            raise ValueError("upstream skipped a command")
        command, self.pending = self.pending, None
        return MarketEvent.from_mapping({"symbol": symbol, "timestamp_ns": elapsed_ns, **command})


class NativeRun:
    """Dispatch all loaded rows, including the opening commands, into a fresh native book."""

    def __init__(self, session: Session, gateway_type: type, book_type: type) -> None:
        self.symbol = session.ticker.upper()
        self.gateway = gateway_type(
            ticker=session.ticker, date=MIDNIGHT.date(), start_h=9, end_h=24, resilience=0
        )
        # Gateway.__init__ warms up its own book. Never double-apply that prefix.
        self.book = book_type(ticker=session.ticker, resilience=0)
        self.dispatch = Dispatch(self.book)
        self.gateway.ob = self.dispatch

    def events(self) -> Iterator[MarketEvent]:
        for row in self.gateway.hist_orders:
            self.gateway._send_to_orderbook(row, is_mine=False)
            # pandas supplies exact nanoseconds. The recording parser uses a
            # separate integer calendar conversion for these same timestamps.
            elapsed = (self.gateway.ob_time - MIDNIGHT).value
            yield self.dispatch.take(self.symbol, int(elapsed))
