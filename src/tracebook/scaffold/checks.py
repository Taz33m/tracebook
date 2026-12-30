"""Portable handoff cases, one small trace per semantic responsibility."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from ..conformance.model import canonical_event_jsonl_line
from ..events import MarketEvent


@dataclass(frozen=True)
class Check:
    name: str
    expectation: str
    events: tuple[MarketEvent, ...]
    extended: bool = False

    @property
    def path(self) -> str:
        folder = "checks/extended" if self.extended else "checks"
        return f"{folder}/{self.name}.jsonl"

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


def cases(*, extended: bool = False) -> tuple[Check, ...]:
    first = _limit(1)
    second = _limit(2, 2)
    sell = _limit(3, 5, "SELL")
    cancel = _event("cancel", order_id=1)
    standard = (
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
    return standard + extended_cases() if extended else standard


# Listing --only choices must not parse extra events on ordinary CLI calls.
_EXTENDED: dict[str, tuple[str, Callable[[], tuple[MarketEvent, ...]]]] = {
    "exact-id": (
        "Keep order 9007199254740993 and owner 37 distinct through a decimal partial fill.",
        lambda: (
            _event("new", order_id=2**53 + 1, owner=37, side="BUY", price=37.75, quantity=1.25),
            _event("new", order_id=6, owner=8, side="SELL", price=37.75, quantity=0.25),
        ),
    ),
    "file-priority": (
        "Order 41 precedes order 7 at the same price despite its later timestamp.",
        lambda: (
            replace(_limit(41, 2, "SELL"), timestamp_ns=5000),
            replace(_limit(7, 3, "SELL"), timestamp_ns=1000),
            replace(_limit(9, 3), timestamp_ns=7000),
        ),
    ),
    "level-sweep": (
        "Show both bid levels. A sell trades one at 101 before two at 99.",
        lambda: (_limit(1, 4, price=99), _limit(2, 1, price=101), _limit(3, 3, "SELL", price=99)),
    ),
    "partial-reduce": (
        "After a fill and a reduction, order 1 still leads with two units.",
        lambda: (
            _limit(1, 5),
            _limit(2, 3),
            _limit(3, 2, "SELL"),
            _event("reduce", order_id=1, quantity=1),
            _limit(4, 3, "SELL"),
        ),
    ),
    "partial-reprice": (
        "Reprice the four remaining units without restoring the two already sold.",
        lambda: (
            _limit(1, 6, "SELL"),
            _limit(2, 2),
            _event("replace", order_id=1, price=101),
        ),
    ),
    "smaller-replace": (
        "Reducing size by replacement keeps the price and moves order 1 behind order 2.",
        lambda: (
            _limit(1, 4),
            _limit(2, 2),
            _event("replace", order_id=1, quantity=1),
            _limit(3, 2, "SELL"),
        ),
    ),
    "invalid-replace": (
        "Reject a zero-price replacement with INVALID_REPLACEMENT and leave the queue unchanged.",
        lambda: (_limit(1), _limit(2), _event("replace", order_id=1, price=0)),
    ),
    "duplicate-reuse": (
        "Reject the active duplicate. A full reduction frees ID 1 for a new ask.",
        lambda: (
            _limit(1),
            _limit(1, 1, "SELL"),
            _event("reduce", order_id=1, quantity=4),
            _limit(1, 2, "SELL"),
        ),
    ),
    "absent-cancel": (
        "Return ORDER_NOT_ACTIVE for an unknown cancel without creating a market.",
        lambda: (_event("cancel", order_id=11),),
    ),
    "market-clear": (
        "ID 1 can rest independently in ALPHA and BETA. Clearing ALPHA keeps BETA's ask.",
        lambda: (
            replace(_limit(1), symbol="ALPHA"),
            replace(_limit(1, 3, "SELL"), symbol="BETA", owner=22),
            replace(_event("clear"), symbol="ALPHA"),
        ),
    ),
}


def extended_names() -> tuple[str, ...]:
    return tuple(_EXTENDED)


def extended_cases() -> tuple[Check, ...]:
    return tuple(
        Check(name, expectation, build(), extended=True)
        for name, (expectation, build) in _EXTENDED.items()
    )


def fixtures(*, extended: bool = False) -> dict[str, bytes]:
    return {case.path: case.encode() for case in cases(extended=extended)}
