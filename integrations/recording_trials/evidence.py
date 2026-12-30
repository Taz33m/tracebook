"""Compare ordered native executions and compact their exact projection."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

from tracebook.events import MarketReplayResult


@dataclass(frozen=True)
class Fill:
    event: int
    buy_id: int
    sell_id: int
    price: float
    quantity: float

    def encode(self) -> bytes:
        return (
            json.dumps(
                [self.event, self.buy_id, self.sell_id, self.price, self.quantity],
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("ascii")


def projected_fills(result: MarketReplayResult) -> list[Fill]:
    return [
        Fill(t.event_index, t.buy_order_id, t.sell_order_id, t.price, t.quantity)
        for t in result.trades
    ]


def fill_digest(fills: Iterable[Fill]) -> str:
    digest = hashlib.sha256()
    for fill in fills:
        digest.update(fill.encode())
    return "sha256:" + digest.hexdigest()


def compare_fills(expected: list[Fill], actual: list[Fill]) -> None:
    for position, (left, right) in enumerate(zip(expected, actual), 1):
        if left != right:
            changed = [k for k, v in vars(left).items() if vars(right)[k] != v]
            raise ValueError(f"fill {position} differs in {', '.join(changed)}")
    if len(expected) != len(actual):
        raise ValueError(f"expected {len(expected)} fills, got {len(actual)}")


def compare_evidence(expected: dict, observed: dict) -> None:
    if expected != observed:
        changed = sorted(
            key
            for key in expected.keys() | observed.keys()
            if key not in expected or key not in observed or expected[key] != observed[key]
        )
        raise ValueError(f"differs from the native oracle in {', '.join(changed)}")
