"""Expected results for the exact FIFO specification, written by hand.

Never copy an expected value from the reference engine. These tests are what
makes the specification an independent check on it.
"""

import ast
from decimal import Context, Inexact, localcontext
from pathlib import Path

import pytest

import tracebook.conformance.exact_spec as exact_spec
from tests.exact_spec_workloads import BUY, SELL, new
from tracebook.conformance.exact_spec import ExactFifoBook, ExactSpecAdapter
from tracebook.conformance.model import ConformanceConfig, ConformanceError
from tracebook.core.order import OrderType, SelfTradePolicy
from tracebook.events import MarketEvent


def _replay(events, config=None):
    adapter = ExactSpecAdapter(config or ConformanceConfig())
    observations = [adapter.apply(event, index) for index, event in enumerate(events, 1)]
    return adapter, observations


def fills(events, config=None):
    """Return per-event lists of (buy_id, sell_id, price, quantity)."""
    _, observations = _replay(events, config)
    return [
        [(fill.buy_order_id, fill.sell_order_id, fill.price, fill.quantity) for fill in item.trades]
        for item in observations
    ]


def resting(events, config=None):
    """Return the last rejection reason and every (id, price, quantity) left."""
    adapter, observations = _replay(events, config)
    orders = [
        (order.order_id, order.price, order.remaining_quantity)
        for book in adapter.snapshot().books
        for order in book.bids + book.asks
    ]
    assert observations[-1].resting_order_count == len(orders)
    assert observations[-1].state_hash == adapter.snapshot().digest()
    return observations[-1].outcome.reason, orders


def test_fifo_and_partial_fill():
    trades = fills([new(1, SELL, 1.0), new(2, SELL, 1.0), new(3, BUY, 1.5)])[2]
    assert trades == [(3, 1, "1", "1"), (3, 2, "1", "0.5")]


def test_better_prices_fill_first_at_the_makers_price():
    asks = [new(1, SELL, 1.0, 1.02), new(2, SELL, 1.0, 1.01), new(3, BUY, 2.0, 1.05)]
    bids = [new(1, BUY, 1.0, 1.01), new(2, BUY, 1.0, 1.02), new(3, SELL, 2.0, 1.00)]
    assert fills(asks)[2] == [(3, 2, "1.01", "1"), (3, 1, "1.02", "1")]
    assert fills(bids)[2] == [(2, 3, "1.02", "1"), (1, 3, "1.01", "1")]


def test_limit_price_stops_the_sweep():
    events = [new(1, SELL, 1.0, 1.01), new(2, SELL, 1.0, 1.02), new(3, BUY, 2.0, 1.01)]
    assert fills(events)[2] == [(3, 1, "1.01", "1")]
    assert resting(events)[1] == [(3, "1.01", "1"), (2, "1.02", "1")]


def test_reduce_keeps_priority_and_replace_loses_it():
    base = [new(1, SELL, 2.0), new(2, SELL, 2.0)]
    reduced = base + [MarketEvent("reduce", "X", 1, quantity=1.0), new(3, BUY, 1.0)]
    replaced = base + [MarketEvent("replace", "X", 1, quantity=1.0), new(3, BUY, 1.0)]
    assert fills(reduced)[3] == [(3, 1, "1", "1")]
    assert fills(replaced)[3] == [(3, 2, "1", "1")]


def test_replacement_can_trade_immediately_under_its_original_id():
    events = [new(1, BUY, 2.0, 1.00), new(2, SELL, 1.0, 1.02)]
    events.append(MarketEvent("replace", "X", 1, price=1.02))
    assert fills(events)[2] == [(1, 2, "1.02", "1")]
    assert resting(events) == (None, [(1, "1.02", "1")])


def test_unfillable_fok_is_applied_and_changes_nothing():
    events = [new(1, SELL, 1.0), new(2, BUY, 1.000000000001, kind=OrderType.FOK)]
    assert resting(events) == (None, [(1, "1", "1")])


def test_exactly_fillable_fok_fills():
    events = [new(1, SELL, 9412.35), new(2, SELL, 9008.75), new(3, SELL, 1661.72)]
    events.append(new(4, BUY, 20082.82, kind=OrderType.FOK))
    assert [fill[3] for fill in fills(events)[3]] == ["9412.35", "9008.75", "1661.72"]
    assert resting(events) == (None, [])


@pytest.mark.parametrize("kind,price", [(OrderType.IOC, 1.0), (OrderType.MARKET, None)])
def test_unfilled_ioc_and_market_remainders_do_not_rest(kind, price):
    events = [new(1, SELL, 1.0), new(2, BUY, 3.0, price, kind)]
    assert fills(events)[1] == [(2, 1, "1", "1")]
    assert resting(events) == (None, [])


@pytest.mark.parametrize(
    "policy,trades,left",
    [
        ("NONE", [(3, 1, "1", "1"), (3, 2, "1", "1")], []),
        ("CANCEL_RESTING", [(3, 2, "1", "1")], [(3, "1", "1")]),
        ("CANCEL_INCOMING", [], [(1, "1", "1"), (2, "1", "1")]),
    ],
)
def test_self_trade_policies(policy, trades, left):
    config = ConformanceConfig(self_trade_policy=SelfTradePolicy[policy])
    events = [new(1, SELL, 1.0, owner=7), new(2, SELL, 1.0, owner=8), new(3, BUY, 2.0, owner=7)]
    assert fills(events, config)[2] == trades
    assert resting(events, config)[1] == left


@pytest.mark.parametrize("policy", ["CANCEL_RESTING", "CANCEL_INCOMING"])
def test_failed_fok_keeps_same_owner_makers(policy):
    config = ConformanceConfig(self_trade_policy=SelfTradePolicy[policy])
    events = [new(1, SELL, 1.0, owner=7), new(2, SELL, 1.0, owner=8)]
    events.append(new(3, BUY, 2.0, kind=OrderType.FOK, owner=7))
    assert resting(events, config) == (None, [(1, "1", "1"), (2, "1", "1")])


def test_cancel_resting_leaves_makers_the_sweep_never_reached():
    config = ConformanceConfig(self_trade_policy=SelfTradePolicy.CANCEL_RESTING)
    events = [new(1, SELL, 1.0, owner=8), new(2, SELL, 1.0, owner=7), new(3, BUY, 1.0, owner=7)]
    assert resting(events, config) == (None, [(2, "1", "1")])


def test_anonymous_orders_are_not_self_trades():
    config = ConformanceConfig(self_trade_policy=SelfTradePolicy.CANCEL_INCOMING)
    assert fills([new(1, SELL, 1.0), new(2, BUY, 1.0)], config)[1] == [(2, 1, "1", "1")]


def test_binary64_tick_rule():
    assert resting([new(1, BUY, 1.0, price=1.015)])[1] == [(1, "1.01", "1")]


def test_subtraction_is_exact():
    events = [new(1, BUY, 4096.02), new(2, SELL, 2170.16)]
    assert resting(events)[1] == [(1, "1", "1925.86")]


def test_rejected_replacement_changes_nothing():
    events = [new(1, BUY, 1.0), new(2, BUY, 1.0), MarketEvent("replace", "X", 1, price=0.001)]
    assert resting(events) == ("INVALID_REPLACEMENT", [(1, "1", "1"), (2, "1", "1")])


@pytest.mark.parametrize(
    "event,reason",
    [
        (new(1, SELL, 1.0), "DUPLICATE_ORDER_ID"),
        (new(2, BUY, 1.0, price=0.001), "INVALID_ORDER"),
        (MarketEvent("cancel", "X", 9), "ORDER_NOT_ACTIVE"),
        (MarketEvent("replace", "X", 9, price=1.0), "ORDER_NOT_ACTIVE"),
        (MarketEvent("reduce", "X", 9, quantity=1.0), "ORDER_NOT_ACTIVE"),
        (MarketEvent("reduce", "X", 1, quantity=1.000000000001), "INVALID_ORDER"),
    ],
)
def test_rejections_change_nothing(event, reason):
    assert resting([new(1, BUY, 1.0), event]) == (reason, [(1, "1", "1")])


@pytest.mark.parametrize(
    "event,reason",
    [
        (new(2, BUY, 1.0, price=1e308), "INVALID_ORDER"),
        (MarketEvent("replace", "X", 1, price=1e308), "INVALID_REPLACEMENT"),
    ],
)
def test_prices_beyond_the_tick_grid_are_rejected(event, reason):
    assert resting([new(1, BUY, 1.0), event]) == (reason, [(1, "1", "1")])


def test_very_large_quantities_stay_exact():
    events = [new(1, BUY, 1e16), new(2, SELL, 0.5)]
    assert resting(events)[1] == [(1, "1", "9999999999999999.5")]


def test_results_ignore_the_callers_decimal_context():
    events = [new(1, SELL, 12345678.91, 1.23), new(2, SELL, 1.5, 1.22), new(3, BUY, 1.52, 1.23)]
    expected = (None, [(1, "1.23", "12345678.89")])
    with localcontext(Context(prec=3, traps=[Inexact])):
        assert resting(events) == expected


def test_snapping_outside_apply_ignores_the_callers_decimal_context():
    book = ExactFifoBook(0.01, SelfTradePolicy.NONE)
    with localcontext(Context(prec=3, traps=[Inexact])):
        assert str(book.snap(12345.678)) == "12345.68"


def test_cancel_and_full_reduction_remove_the_order():
    base = [new(1, BUY, 1.0), new(2, BUY, 2.0)]
    assert resting(base + [MarketEvent("cancel", "X", 1)])[1] == [(2, "1", "2")]
    assert resting(base + [MarketEvent("reduce", "X", 1, quantity=1.0)])[1] == [(2, "1", "2")]


def test_clear_affects_one_symbol_and_frees_its_ids():
    events = [new(1, BUY, 1.0), new(1, BUY, 2.0, symbol="Y"), MarketEvent("clear", "X")]
    assert resting(events) == (None, [(1, "1", "2")])
    assert resting(events + [new(1, BUY, 3.0)]) == (None, [(1, "1", "3"), (1, "1", "2")])


def test_books_appear_on_new_or_clear_only():
    adapter, _ = _replay(
        [
            MarketEvent("cancel", "CANCELLED", 1),
            MarketEvent("clear", "CLEARED"),
            new(1, BUY, 1.0, price=0.001, symbol="REJECTED"),
        ]
    )
    assert [book.symbol for book in adapter.snapshot().books] == ["CLEARED", "REJECTED"]


def test_refuses_what_it_does_not_define():
    with pytest.raises(ConformanceError, match="FIFO only"):
        ExactSpecAdapter(ConformanceConfig(matching_algorithm="pro_rata"))
    with pytest.raises(ConformanceError, match="twelve decimal places"):
        ExactSpecAdapter(ConformanceConfig()).apply(new(1, BUY, 1e-13), 1)


def test_does_not_import_the_engine():
    forbidden = {"matching_engine", "orderbook", "price_level", "replay", "reference"}
    imported = set()
    for node in ast.walk(ast.parse(Path(exact_spec.__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            imported.update((node.module or "").split("."))
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(part for alias in node.names for part in alias.name.split("."))
    assert "MarketEvent" in imported
    assert not imported & (forbidden | {"_apply_event"})
