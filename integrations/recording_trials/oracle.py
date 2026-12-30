"""Ground truth comes from native gateway calls, independently of the field mapping."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterator

from tracebook.events import MarketEvent

from .evidence import Fill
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
        self.fills: list[Fill] = []
        self.prefix: list[MarketEvent] = []
        self._started = False

    def _record_fills(self, index: int) -> None:
        trades = self.book.trades
        for pos in range(len(self.fills), self.book.ntrds):
            active = int(trades["agg_ord"][pos])
            passive = int(trades["pas_ord"][pos])
            buyer, seller = (active, passive) if trades["buy_init"][pos] else (passive, active)
            self.fills.append(
                Fill(index, buyer, seller, float(trades["price"][pos]), float(trades["vol"][pos]))
            )

    @property
    def open_orders(self) -> int:
        return sum(bool(order.active) for order in self.book._orders.values())

    def events(self) -> Iterator[MarketEvent]:
        if self._started:
            raise ValueError("native run already consumed; use a fresh gateway and book")
        self._started = True
        for index, row in enumerate(self.gateway.hist_orders, 1):
            self.gateway._send_to_orderbook(row, is_mine=False)
            self._record_fills(index)
            # pandas supplies exact nanoseconds. The recording parser uses a
            # separate integer calendar conversion for these same timestamps.
            elapsed = (self.gateway.ob_time - MIDNIGHT).value
            event = self.dispatch.take(self.symbol, int(elapsed))
            if index <= 256:
                self.prefix.append(event)
            yield event


def measure_native(native: NativeRun) -> dict:
    """Rebuild oracle digests from upstream dispatches only, without the recording mapper."""
    import hashlib
    from collections import Counter

    from tracebook.conformance.model import canonical_event_jsonl_line
    from .evidence import fill_digest

    digest = hashlib.sha256()
    operations: Counter[str] = Counter()
    for event in native.events():
        digest.update(canonical_event_jsonl_line(event))
        operations[event.op] += 1
    return {
        "commands": sum(operations.values()),
        "operations": dict(operations),
        "trace_sha256": "sha256:" + digest.hexdigest(),
        "fills": len(native.fills),
        "fills_sha256": fill_digest(native.fills),
        "active": native.open_orders,
    }
