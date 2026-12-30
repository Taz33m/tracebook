"""Portable handoff cases, one small trace per semantic responsibility."""

from __future__ import annotations

from dataclasses import dataclass

from ..conformance.model import canonical_event_jsonl_line
from ..events import MarketEvent


@dataclass(frozen=True)
class Check:
    name: str
    expectation: str
    events: tuple[MarketEvent, ...]

    @property
    def path(self) -> str:
        return f"checks/{self.name}.jsonl"

    def encode(self) -> bytes:
        return b"".join(canonical_event_jsonl_line(e) for e in self.events)


def _event(op: str, **fields) -> MarketEvent:
    return MarketEvent.from_mapping(dict(symbol="TEST", op=op, **fields))


def _limit(order: int, quantity: int = 4, side: str = "BUY", *, price: int = 100) -> MarketEvent:
    return _event(
        "new",
        order_id=order,
        owner=order,
        side=side,
        price=price,
        quantity=quantity,
        order_type="LIMIT",
    )


def cases() -> tuple[Check, ...]:
    first = _limit(1)
    second = _limit(2, 2)
    sell = _limit(3, 5, "SELL")
    cancel = _event("cancel", order_id=1)
    return (
        Check("limit", "Order 1 rests with four units at 100.", (first,)),
        Check("cancel", "Only order 2 survives cancellation.", (first, second, cancel)),
        Check(
            "reduce",
            "Remove one unit and keep order 1 ahead of 2.",
            (first, second, _event("reduce", order_id=1, quantity=1), sell),
        ),
        Check(
            "replace",
            "Replacing order 1 at 100 moves it behind order 2.",
            (first, second, _event("replace", order_id=1, price=100, quantity=5), sell),
        ),
        Check(
            "fifo",
            "After a partial fill, order 1 trades before order 2.",
            (first, second, _limit(4, 1, "SELL"), sell),
        ),
        Check(
            "reject", "A repeated cancellation returns ORDER_NOT_ACTIVE.", (first, cancel, cancel)
        ),
        Check(
            "clear", "Clearing TEST removes all resting orders.", (first, second, _event("clear"))
        ),
        Check(
            "tick-grid",
            "On a 0.01 grid a bid at 100.004 rests at 100.",
            (_event("new", order_id=1, owner=1, side="BUY", price=100.004, quantity=1),),
        ),
        Check(
            "cross-buy",
            "A buy at 101 trades one unit at the resting ask of 100.",
            (_limit(1, 3, "SELL"), _limit(2, 1, price=101)),
        ),
        Check(
            "cross-sell",
            "A sell at 99 trades one unit at the resting bid of 100.",
            (_limit(1, 3), _limit(2, 1, "SELL", price=99)),
        ),
        Check(
            "cross-replace",
            "Repricing a bid from 99 to 101 trades one unit at the resting ask of 100.",
            (
                _limit(1, 1, price=99),
                _limit(2, 3, "SELL"),
                _event("replace", order_id=1, price=101),
            ),
        ),
    )


def fixtures() -> dict[str, bytes]:
    return {case.path: case.encode() for case in cases()}
