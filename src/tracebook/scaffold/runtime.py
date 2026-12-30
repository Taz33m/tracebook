"""Small Python binding surface for native engines. Framing stays in serve_stdio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
from decimal import Decimal

from ..conformance.model import (
    BookSnapshot,
    BookState,
    ConformanceConfig,
    EngineMetadata,
    Observation,
    Outcome,
    TradeFill,
    RestingOrder,
    canonical_decimal,
)
from ..events import MarketEvent


@dataclass(frozen=True)
class Result:
    outcome: Outcome
    fills: tuple[TradeFill, ...] = ()


def applied(*fills: TradeFill) -> Result:
    return Result(Outcome("applied"), fills)


def rejected(reason: str, message: str | None = None) -> Result:
    return Result(Outcome("rejected", reason, message))


class Binding:
    """Implement each operation against the engine and return native observations."""

    metadata: EngineMetadata

    def __init__(self, config: ConformanceConfig) -> None:
        self.config = config

    def submit(self, event: MarketEvent) -> Result:
        raise NotImplementedError("engine.py: implement submit")

    def cancel(self, event: MarketEvent) -> Result:
        raise NotImplementedError("engine.py: implement cancel")

    def replace(self, event: MarketEvent) -> Result:
        raise NotImplementedError("engine.py: implement replace")

    def reduce(self, event: MarketEvent) -> Result:
        raise NotImplementedError("engine.py: implement reduce")

    def clear(self, event: MarketEvent) -> Result:
        raise NotImplementedError("engine.py: implement clear")

    def books(self) -> Iterable[BookSnapshot]:
        raise NotImplementedError("engine.py: implement books")

    def resting(
        self, order_id: int, owner: int, price: int | Decimal | str, remaining: int | Decimal | str
    ) -> RestingOrder:
        return RestingOrder(
            order_id,
            canonical_decimal(price),
            canonical_decimal(remaining, self.config.quantity_decimal_places),
            owner,
        )

    def fill(
        self,
        symbol: str,
        buy: int,
        sell: int,
        price: int | Decimal | str,
        size: int | Decimal | str,
    ) -> TradeFill:
        return TradeFill(
            symbol,
            buy,
            sell,
            canonical_decimal(price),
            canonical_decimal(size, self.config.quantity_decimal_places),
        )

    def snapshot(self) -> BookState:
        return BookState(tuple(sorted(self.books(), key=lambda b: b.symbol)))

    def apply(self, event: MarketEvent, index: int) -> Observation:
        dispatch = {
            "new": self.submit,
            "cancel": self.cancel,
            "replace": self.replace,
            "reduce": self.reduce,
            "clear": self.clear,
        }
        result = dispatch[event.op](event)
        if not isinstance(result, Result) or not isinstance(result.outcome, Outcome):
            raise TypeError(f"{event.op}: return applied(*fills) or rejected(code)")
        if not isinstance(result.fills, tuple) or not all(
            isinstance(f, TradeFill) for f in result.fills
        ):
            raise TypeError(f"{event.op}: expected ordered TradeFill objects")
        if result.outcome.status == "rejected" and result.fills:
            raise ValueError(f"{event.op}: rejected command reported executions")
        book = self.snapshot()
        return Observation(index, result.outcome, result.fills, book.digest(), book.order_count)

    def close(self) -> None:
        """Override when the native engine needs to release resources."""
