"""An exact, deliberately naive specification of FIFO matching.

This module answers "who checks the reference engine?". It restates the rules in
docs/conformance.md with decimal arithmetic and plain lists, and it shares no
matching code with the engine. Clarity matters more than speed here: keep it
short enough to review against the contract in one sitting.

It covers FIFO only. If it and the reference disagree, the written contract
decides which one is wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Context, Decimal, localcontext
from typing import Dict, List, Optional, Tuple

from .._version import __version__
from ..core.order import OrderSide, OrderType, SelfTradePolicy
from ..events import MarketEvent
from .model import (
    BookSnapshot,
    BookState,
    ConformanceConfig,
    ConformanceError,
    EngineMetadata,
    Observation,
    Outcome,
    RestingOrder,
    TradeFill,
    canonical_decimal,
)

ANONYMOUS_OWNER = -1
QUANTITY_PLACES = 12
# Wide enough for any finite float at twelve places, whatever the caller has set.
EXACT_CONTEXT = Context(prec=400)


@dataclass
class SpecOrder:
    """One order and the quantity it still wants."""

    order_id: int
    side: OrderSide
    price: Decimal
    quantity: Decimal
    owner: int


@dataclass(frozen=True)
class SpecTrade:
    """One fill at the maker's price."""

    buy_order_id: int
    sell_order_id: int
    price: Decimal
    quantity: Decimal


class ExactFifoBook:
    """One symbol's book. ``orders`` is always in arrival order."""

    def __init__(self, tick_size: float, policy: SelfTradePolicy) -> None:
        self.tick_size = tick_size
        self.policy = policy
        self.orders: List[SpecOrder] = []

    def apply(self, event: MarketEvent) -> Tuple[Optional[str], List[SpecTrade]]:
        """Apply one event. Return a rejection code, or None, and any trades."""
        with localcontext(EXACT_CONTEXT):
            return self._apply(event)

    def _apply(self, event: MarketEvent) -> Tuple[Optional[str], List[SpecTrade]]:
        if event.op == "clear":
            self.orders.clear()
            return None, []
        current = next((order for order in self.orders if order.order_id == event.order_id), None)
        if event.op == "new":
            return ("DUPLICATE_ORDER_ID", []) if current else self._new(event)
        if current is None:
            return "ORDER_NOT_ACTIVE", []
        if event.op == "cancel":
            self.orders.remove(current)
            return None, []
        if event.op == "reduce":
            return self._reduce(current, _quantity(event)), []
        return self._replace(current, event)

    def _new(self, event: MarketEvent) -> Tuple[Optional[str], List[SpecTrade]]:
        if event.order_id is None or event.side is None:
            raise ConformanceError("new events require an order id and side")
        is_market = event.order_type == OrderType.MARKET
        price = Decimal(0) if is_market else self.snap(event.price)
        quantity = _quantity(event)
        if quantity <= 0 or (price <= 0 and not is_market):
            return "INVALID_ORDER", []
        order = SpecOrder(event.order_id, OrderSide(event.side), price, quantity, event.owner)
        return None, self._match(order, OrderType(event.order_type))

    def _reduce(self, order: SpecOrder, quantity: Decimal) -> Optional[str]:
        if quantity > order.quantity:
            return "INVALID_ORDER"
        order.quantity -= quantity  # In place, so queue priority is kept.
        if order.quantity == 0:
            self.orders.remove(order)
        return None

    def _replace(
        self, order: SpecOrder, event: MarketEvent
    ) -> Tuple[Optional[str], List[SpecTrade]]:
        price = order.price if event.price is None else self.snap(event.price)
        quantity = order.quantity if event.quantity is None else _quantity(event)
        if price <= 0 or quantity <= 0:
            return "INVALID_REPLACEMENT", []
        self.orders.remove(order)  # Cancel-and-new, so queue priority is lost.
        return None, self._match(replace(order, price=price, quantity=quantity), OrderType.LIMIT)

    def _match(self, taker: SpecOrder, order_type: OrderType) -> List[SpecTrade]:
        limit = None if order_type == OrderType.MARKET else taker.price
        if order_type == OrderType.FOK and self._fillable(taker, limit) < taker.quantity:
            return []
        trades: List[SpecTrade] = []
        for maker in self.reachable(taker.side, limit):
            if taker.quantity == 0:
                break
            if self._is_self_trade(taker, maker):
                if self.policy == SelfTradePolicy.CANCEL_INCOMING:
                    return trades
                self.orders.remove(maker)
                continue
            fill = min(taker.quantity, maker.quantity)
            taker.quantity -= fill
            maker.quantity -= fill
            if maker.quantity == 0:
                self.orders.remove(maker)
            buyer, seller = (taker, maker) if taker.side == OrderSide.BUY else (maker, taker)
            trades.append(SpecTrade(buyer.order_id, seller.order_id, maker.price, fill))
        if taker.quantity > 0 and order_type == OrderType.LIMIT:
            self.orders.append(taker)
        return trades

    def _fillable(self, taker: SpecOrder, limit: Optional[Decimal]) -> Decimal:
        available = Decimal(0)
        for maker in self.reachable(taker.side, limit):
            if not self._is_self_trade(taker, maker):
                available += maker.quantity
            elif self.policy == SelfTradePolicy.CANCEL_INCOMING:
                break
        return available

    def reachable(self, side: OrderSide, limit: Optional[Decimal]) -> List[SpecOrder]:
        """Return the makers a taker on ``side`` can trade with, in matching order."""
        if side == OrderSide.BUY:
            return [m for m in self.queue(OrderSide.SELL) if limit is None or m.price <= limit]
        return [m for m in self.queue(OrderSide.BUY) if limit is None or m.price >= limit]

    def queue(self, side: OrderSide) -> List[SpecOrder]:
        """Return one side, best price first. The stable sort keeps arrival order."""
        orders = [order for order in self.orders if order.side == side]
        return sorted(orders, key=lambda order: order.price, reverse=side == OrderSide.BUY)

    def _is_self_trade(self, taker: SpecOrder, maker: SpecOrder) -> bool:
        if self.policy == SelfTradePolicy.NONE or taker.owner == ANONYMOUS_OWNER:
            return False
        return taker.owner == maker.owner

    def snap(self, price: Optional[float]) -> Decimal:
        """Apply the documented binary64 division, rounding ties to even."""
        if price is None:
            raise ConformanceError("a limit price is required")
        ticks = price / self.tick_size
        if not math.isfinite(ticks):
            return Decimal(0)  # Beyond the grid, so callers reject it like a zero price.
        return EXACT_CONTEXT.multiply(Decimal(round(ticks)), Decimal(repr(self.tick_size)))


def _quantity(event: MarketEvent) -> Decimal:
    """Read a quantity exactly as it was written."""
    if event.quantity is None:
        raise ConformanceError(f"{event.op} requires a quantity")
    quantity = Decimal(repr(event.quantity))
    if quantity != round(quantity, QUANTITY_PLACES):
        raise ConformanceError("the exact specification accepts up to twelve decimal places")
    return quantity


class ExactSpecAdapter:
    """Expose the specification through the engine-adapter interface."""

    def __init__(self, config: ConformanceConfig) -> None:
        if config.matching_algorithm != "fifo":
            raise ConformanceError("the exact specification covers FIFO only")
        self.config = config
        self.metadata = EngineMetadata("tracebook-exact-spec", __version__, "Python")
        self.books: Dict[str, ExactFifoBook] = {}

    def apply(self, event: MarketEvent, index: int) -> Observation:
        """Apply one event and return its canonical observable outcome."""
        if event.op in {"new", "clear"} and event.symbol not in self.books:
            self.books[event.symbol] = self._empty_book()
        reason, trades = self.books.get(event.symbol, self._empty_book()).apply(event)
        outcome = Outcome("applied") if reason is None else Outcome("rejected", reason, reason)
        fills = tuple(
            TradeFill(
                symbol=event.symbol,
                buy_order_id=trade.buy_order_id,
                sell_order_id=trade.sell_order_id,
                price=canonical_decimal(trade.price),
                quantity=self._rounded(trade.quantity),
            )
            for trade in trades
        )
        state = self.snapshot()
        return Observation(index, outcome, fills, state.digest(), state.order_count)

    def snapshot(self) -> BookState:
        """Return every resting order in matching-priority order."""
        return BookState(
            tuple(
                BookSnapshot(
                    symbol,
                    self._resting(book.queue(OrderSide.BUY)),
                    self._resting(book.queue(OrderSide.SELL)),
                )
                for symbol, book in sorted(self.books.items())
            )
        )

    def close(self) -> None:
        """The specification owns no external resources."""

    def _empty_book(self) -> ExactFifoBook:
        return ExactFifoBook(self.config.tick_size, self.config.self_trade_policy)

    def _rounded(self, quantity: Decimal) -> str:
        return canonical_decimal(quantity, self.config.quantity_decimal_places)

    def _resting(self, orders: List[SpecOrder]) -> Tuple[RestingOrder, ...]:
        return tuple(
            RestingOrder(
                order_id=order.order_id,
                price=canonical_decimal(order.price),
                remaining_quantity=self._rounded(order.quantity),
                owner=order.owner,
                order_type=OrderType.LIMIT.name,
            )
            for order in orders
        )
