"""Hand-written and generated FIFO workloads for the exact specification tests."""

from tracebook.core.order import OrderSide, OrderType
from tracebook.events import MarketEvent

BUY, SELL = OrderSide.BUY, OrderSide.SELL


def new(order_id, side, quantity, price=1.0, kind=OrderType.LIMIT, owner=-1, symbol="X"):
    """Build one submission with short defaults."""
    return MarketEvent("new", symbol, order_id, side, kind, price, quantity, owner)
