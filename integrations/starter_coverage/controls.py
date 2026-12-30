"""Change one translation at a time, without inspecting fixture names or trace indexes."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

from tracebook.conformance.model import (
    BookSnapshot,
    BookState,
    ConformanceConfig,
    EngineMetadata,
    Outcome,
    TradeFill,
    canonical_decimal,
    RestingOrder,
)
from tracebook.conformance.protocol import AdapterFactory
from tracebook.events import MarketEvent
from tracebook.scaffold.runtime import Binding, Result

# The clean pass-through is mandatory before testing any behavioral controls.
CLEAN = "unchanged"
BINDING = (
    "opposite-side",
    "source-as-owner",
    "binary64-id",
    "integer-size",
    "integer-price",
    "missing-owner",
    "best-level-only",
    "three-level-cap",
    "sort-by-source",
    "sort-by-time",
    "incoming-price",
    "first-price-for-all",
    "reverse-fills",
    "reverse-buy-fills",
    "fill-id-as-float",
    "cancel-missing-applied",
    "duplicate-applied",
)
RUNTIME = ("duplicate-resting-row", "rejection-with-fill")
EXCLUDED = ("discard-timestamp", "rewrite-rejection-message")


def _request(fault: str, event: MarketEvent) -> MarketEvent:
    if fault == "discard-timestamp":
        return replace(event, timestamp_ns=None)
    if fault == "binary64-id" and event.order_id is not None:
        return replace(event, order_id=int(float(event.order_id)))
    if fault == "integer-price" and event.price is not None:
        return replace(event, price=int(event.price))
    if fault == "integer-size" and event.quantity is not None:
        return replace(event, quantity=int(event.quantity))
    if event.op == "new":
        if fault == "opposite-side" and event.side is not None:
            return replace(event, side=type(event.side)(-event.side.value))
        if fault == "source-as-owner" and event.order_id is not None:
            return replace(event, owner=event.order_id)
    return event


def _result(
    fault: str, event: MarketEvent, outcome: Outcome, fills: tuple[TradeFill, ...]
) -> Result:
    if fault == "incoming-price" and event.price is not None:
        fills = tuple(replace(f, price=canonical_decimal(event.price)) for f in fills)
    if fault == "first-price-for-all" and fills:
        fills = tuple(replace(f, price=fills[0].price) for f in fills)
    if fault == "reverse-fills" or (
        fault == "reverse-buy-fills" and fills and fills[0].buy_order_id == event.order_id
    ):
        fills = fills[::-1]
    if fault == "fill-id-as-float":
        fills = tuple(
            replace(
                f,
                buy_order_id=int(float(f.buy_order_id)),
                sell_order_id=int(float(f.sell_order_id)),
            )
            for f in fills
        )
    if outcome.status == "rejected":
        if fault == "cancel-missing-applied" and event.op == "cancel":
            outcome = Outcome("applied")
        if fault == "duplicate-applied" and outcome.reason == "DUPLICATE_ORDER_ID":
            outcome = Outcome("applied")
        if fault == "rejection-with-fill":
            fills = (TradeFill(event.symbol, 101, 102, "1", "1"),)
        if fault == "rewrite-rejection-message":
            outcome = replace(outcome, message="alternate native diagnostic")
    return Result(outcome, fills)


class Control(Binding):
    """Test-only Python boundary around an unmodified engine, one behavior per run."""

    def __init__(self, config: ConformanceConfig, factory: AdapterFactory, fault: str):
        if fault not in (CLEAN, *BINDING, *RUNTIME, *EXCLUDED):
            raise ValueError(f"unknown control {fault!r}")
        super().__init__(config)
        self.fault = fault
        self.metadata = EngineMetadata(f"starter-control/{fault}", "1", "Python")
        self.engine = factory(config)
        self.native = BookState()
        self.index = 0
        self.times: dict[tuple[str, int], int] = {}

    def close(self) -> None:
        self.engine.close()

    def _execute(self, event: MarketEvent) -> Result:
        self.index += 1
        command = _request(self.fault, event)
        observation = self.engine.apply(command, self.index)
        self.native = self.engine.snapshot()
        if (
            observation.index != self.index
            or observation.state_hash != self.native.digest()
            or observation.resting_order_count != self.native.order_count
        ):
            raise ValueError("underlying engine observation disagrees with its live snapshot")
        if (
            observation.outcome.status == "applied"
            and command.op in {"new", "replace"}
            and command.order_id is not None
        ):
            stamp = command.timestamp_ns if command.timestamp_ns is not None else self.index
            self.times[command.symbol, command.order_id] = stamp
        return _result(self.fault, event, observation.outcome, observation.trades)

    submit = cancel = reduce = replace = clear = _execute

    def _side(self, symbol: str, rows: tuple[RestingOrder, ...]) -> tuple[RestingOrder, ...]:
        if self.fault == "missing-owner":
            return tuple(replace(row, owner=-1) for row in rows)
        if self.fault == "duplicate-resting-row" and rows:
            return rows + rows[:1]
        levels = list(dict.fromkeys(row.price for row in rows))
        if self.fault in {"best-level-only", "three-level-cap"}:
            visible = levels[:1] if self.fault == "best-level-only" else levels[:3]
            return tuple(row for row in rows if row.price in visible)
        if self.fault in {"sort-by-source", "sort-by-time"}:

            def priority(row: RestingOrder) -> tuple[int, int]:
                key = row.order_id
                if self.fault == "sort-by-time":
                    key = self.times[symbol, row.order_id]
                return levels.index(row.price), key

            return tuple(sorted(rows, key=priority))
        return rows

    def books(self) -> Iterable[BookSnapshot]:
        for book in self.native.books:
            yield BookSnapshot(
                book.symbol, self._side(book.symbol, book.bids), self._side(book.symbol, book.asks)
            )
