"""Hand-written and generated FIFO workloads for the exact specification tests."""

import random
from decimal import Decimal

from tracebook.conformance.exact_spec import ExactFifoBook, ExactSpecAdapter
from tracebook.conformance.model import ConformanceConfig
from tracebook.core.order import OrderSide, OrderType, SelfTradePolicy
from tracebook.events import MarketEvent

BUY, SELL = OrderSide.BUY, OrderSide.SELL


def new(order_id, side, quantity, price=1.0, kind=OrderType.LIMIT, owner=-1, symbol="X"):
    """Build one submission with short defaults."""
    return MarketEvent("new", symbol, order_id, side, kind, price, quantity, owner)


KINDS = ("halves", "tenths", "large", "smallest")
_LOT = Decimal("1e-12")
_CENT = Decimal("0.01")


def _draw_quantity(rng, kind):
    if kind == "halves":
        return rng.choice([0.5, 1.0, 2.0, 3.0, 5.0])
    if kind == "tenths":
        return float(Decimal(rng.randrange(1, 60)) / 10)
    if kind == "large":
        return float(rng.randrange(10_000_000, 900_000_001) * _CENT)
    if kind == "smallest":
        lots = [rng.randrange(1, 6), 10**12 + rng.randrange(-3, 4), rng.randrange(1, 10**14)]
        return float(rng.choice(lots) * _LOT)
    raise ValueError(f"unknown workload kind: {kind}")


def _draw_price(rng):
    on_grid = float(Decimal(100) + _CENT * rng.randrange(-3, 4))
    return rng.choice([on_grid] * 6 + [99.997, 100.004, 100.015])


def _draw_new(rng, kind, book, order_id):
    side = rng.choice([BUY, SELL])
    order_type = rng.choices(
        [OrderType.LIMIT, OrderType.MARKET, OrderType.IOC, OrderType.FOK], [6, 1, 1, 2]
    )[0]
    price = None if order_type == OrderType.MARKET else _draw_price(rng)
    quantity = _draw_quantity(rng, kind)
    if order_type == OrderType.FOK and rng.random() < 0.7:
        # Ask for exactly what is there: the boundary float residue gets wrong.
        available = sum(maker.quantity for maker in book.reachable(side, Decimal(repr(price))))
        quantity = float(available) or quantity
    return new(order_id, side, quantity, price, order_type, owner=rng.randrange(4))


def _draw_replacement(rng, kind, order_id, bad_prices):
    if bad_prices and rng.random() < 0.2:
        return MarketEvent("replace", "X", order_id, price=0.001)
    fields = rng.choice([("price",), ("quantity",), ("price", "quantity")])
    return MarketEvent(
        "replace",
        "X",
        order_id,
        price=_draw_price(rng) if "price" in fields else None,
        quantity=_draw_quantity(rng, kind) if "quantity" in fields else None,
    )


def spec_trace(kind, seed, events=120, bad_prices=True):
    """Generate a FIFO trace whose choices never consult the reference engine."""
    rng = random.Random(seed)
    adapter = ExactSpecAdapter(ConformanceConfig())
    trace = []
    for index in range(1, events + 1):
        book = adapter.books.get("X") or ExactFifoBook(0.01, SelfTradePolicy.NONE)
        roll = rng.random()
        if not book.orders or roll < 0.62:
            event = _draw_new(rng, kind, book, order_id=index)
        else:
            order = rng.choice(book.orders)
            if roll < 0.74:
                event = MarketEvent("cancel", "X", order.order_id)
            elif roll < 0.86:
                half = float((order.quantity / 2).quantize(_LOT))
                amounts = [float(order.quantity), half, _draw_quantity(rng, kind)]
                amount = rng.choice(amounts) or float(order.quantity)
                event = MarketEvent("reduce", "X", order.order_id, quantity=amount)
            elif roll < 0.96:
                event = _draw_replacement(rng, kind, order.order_id, bad_prices)
            elif roll < 0.99:
                event = new(order.order_id, BUY, 1.0, 100.0)
            else:
                event = MarketEvent("clear", "X")
        trace.append(event)
        adapter.apply(event, index)
    return trace
