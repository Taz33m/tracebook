"""Change one translation at a time, without inspecting fixture names or trace indexes."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from typing import Iterable

from tracebook.conformance.model import (
    BookSnapshot,
    BookState,
    ConformanceConfig,
    EngineMetadata,
    Outcome,
    RestingOrder,
    TradeFill,
    canonical_decimal,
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
    "cancel-before-validation",
    "reduce-as-replace",
    "partial-reduce-as-replace",
    "downsize-in-place",
    "replace-missing-price-zero",
    "replace-from-submitted",
    "retired-id-blocked",
    "global-id",
    "clear-all",
    "unknown-creates-book",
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
        self.submitted: dict[tuple[str, int], float] = {}
        self.filled: set[tuple[str, int]] = set()
        self.last: MarketEvent | None = None
        self.times: dict[tuple[str, int], int] = {}

    def close(self) -> None:
        self.engine.close()

    def _translate(self, event: MarketEvent) -> tuple[MarketEvent, Outcome | None] | Result:
        live = {(b.symbol, o.order_id): o for b in self.native.books for o in (*b.bids, *b.asks)}
        fault = self.fault
        if event.order_id is None:
            return event, None
        key = (event.symbol, event.order_id)
        if event.op == "new":
            if fault == "global-id":
                for symbol, order_id in live:
                    if order_id == event.order_id:
                        return replace(event, symbol=symbol), None
            if fault == "retired-id-blocked" and key in self.submitted and key not in live:
                return Result(Outcome("rejected", "DUPLICATE_ORDER_ID"))
        if key in live:
            left = Decimal(live[key].remaining_quantity)
            submitted = self.submitted[key]
            partial = key in self.filled
            quantity = Decimal(str(event.quantity)) if event.quantity is not None else None
            if event.op == "replace":
                if fault == "cancel-before-validation" and (event.price == 0 or quantity == 0):
                    return replace(event, op="cancel"), Outcome("rejected", "INVALID_REPLACEMENT")
                if fault == "replace-from-submitted" and quantity is None and partial:
                    return replace(event, quantity=submitted), None
                if fault == "replace-missing-price-zero" and event.price is None:
                    return replace(event, price=0), None
                if (
                    fault == "downsize-in-place"
                    and event.price is None
                    and quantity is not None
                    and quantity < left
                ):
                    return replace(event, op="reduce", quantity=float(left - quantity)), None
            if event.op == "reduce" and quantity is not None and quantity < left:
                if fault == "reduce-as-replace" or (
                    partial and fault == "partial-reduce-as-replace"
                ):
                    return replace(event, op="replace", quantity=float(left - quantity)), None
        return _request(fault, event), None

    def _execute(self, event: MarketEvent) -> Result:
        self.last = event
        translated = self._translate(event)
        if isinstance(translated, Result):
            return translated
        command, override = translated
        self.index += 1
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
            self.filled.discard((command.symbol, command.order_id))
            if command.quantity is not None:
                self.submitted[command.symbol, command.order_id] = command.quantity
        for fill in observation.trades:
            self.filled.update(
                ((fill.symbol, fill.buy_order_id), (fill.symbol, fill.sell_order_id))
            )
        return _result(self.fault, event, override or observation.outcome, observation.trades)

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
        if self.fault == "unknown-creates-book" and self.last and self.last.op == "cancel":
            if self.last.symbol not in {b.symbol for b in self.native.books}:
                yield BookSnapshot(self.last.symbol)
        for book in self.native.books:
            if self.fault == "clear-all" and self.last and self.last.op == "clear":
                yield BookSnapshot(book.symbol)
                continue
            yield BookSnapshot(
                book.symbol, self._side(book.symbol, book.bids), self._side(book.symbol, book.asks)
            )
