"""Check the reference engine against the exact FIFO specification."""

from decimal import Context, localcontext

import pytest

from tests.exact_spec_workloads import BUY, KINDS, SELL, new, spec_trace
from tracebook.conformance.campaign import (
    campaign_profile_names,
    generate_campaign_trace,
    get_campaign_profile,
)
from tracebook.conformance.compare import run_conformance
from tracebook.conformance.exact_spec import ExactSpecAdapter
from tracebook.conformance.model import ConformanceConfig
from tracebook.core.matching_engine import MatchingEngine
from tracebook.core.order import OrderType, SelfTradePolicy
from tracebook.core.orderbook import OrderBook
from tracebook.events import MarketEvent
from tracebook.core.price_level import PriceLevel, PriceLevelManager


def assert_agreement(events, config=None):
    report = run_conformance(events, ExactSpecAdapter, config)
    assert report.conformant, report.divergence.to_dict()
    assert report.compared_events == len(events)


@pytest.mark.parametrize("profile", campaign_profile_names())
def test_reference_agrees_on_campaign_profiles(profile):
    config = get_campaign_profile(profile).config
    for seed in range(5):
        assert_agreement(generate_campaign_trace(profile, seed, 200), config)


@pytest.mark.parametrize("policy", list(SelfTradePolicy), ids=lambda policy: policy.name)
@pytest.mark.parametrize("kind", KINDS)
def test_reference_agrees_on_specification_driven_traces(kind, policy):
    config = ConformanceConfig(self_trade_policy=policy)
    for seed in range(10):
        assert_agreement(spec_trace(kind, seed), config)


def test_generated_traces_reach_the_cases_they_exist_for():
    reasons, operations, order_types, complete_foks = set(), set(), set(), 0
    for seed in range(10):
        adapter = ExactSpecAdapter(ConformanceConfig())
        for index, event in enumerate(spec_trace("tenths", seed), 1):
            observation = adapter.apply(event, index)
            reasons.add(observation.outcome.reason)
            operations.add(event.op)
            if event.op == "new":
                order_types.add(event.order_type)
                complete_foks += event.order_type == OrderType.FOK and bool(observation.trades)
    assert reasons == {None, "DUPLICATE_ORDER_ID", "INVALID_ORDER", "INVALID_REPLACEMENT"}
    assert operations == {"new", "cancel", "reduce", "replace", "clear"}
    assert order_types == set(OrderType)
    assert complete_foks > 10


def _newest_first(level):
    return next(reversed(level.orders)) if level.orders else -1


def _reduce_and_requeue(original):
    def update(manager, order_id, quantity):
        updated = original(manager, order_id, quantity)
        order = manager.orders.get(order_id)
        if order is not None:
            queue = manager.price_levels[manager.price_to_tick(order.price)].orders
            queue[order_id] = queue.pop(order_id)
        return updated

    return update


@pytest.mark.parametrize(
    "owner,method,defect,category",
    [
        (PriceLevel, "get_first_order_id", _newest_first, "trades"),
        (MatchingEngine, "_can_fully_fill", lambda engine, order: True, "trades"),
        (
            PriceLevelManager,
            "update_order_quantity",
            _reduce_and_requeue(PriceLevelManager.update_order_quantity),
            "book_state",
        ),
    ],
    ids=["newest-first", "fok-ignores-size", "reduce-loses-priority"],
)
def test_planted_reference_defects_are_caught(monkeypatch, owner, method, defect, category):
    traces = [generate_campaign_trace("fifo-full-v1", seed, 200) for seed in range(5)]
    monkeypatch.setattr(owner, method, defect)
    divergences = [run_conformance(trace, ExactSpecAdapter).divergence for trace in traces]
    assert category in {divergence.category for divergence in divergences if divergence}


@pytest.mark.parametrize("price", [0.001, 1e308])
def test_rejected_replacement_leaves_the_book_alone(price):
    book = OrderBook("X", tick_size=0.01)
    log, seen = book.start_recording(), []
    first = book.submit_limit_order(BUY, 1.0, 1.0).order
    second = book.submit_limit_order(BUY, 1.0, 1.0).order
    book.register_order_callback(lambda *args: seen.append(args))
    before = (len(log.events), dict(book.stats))
    assert not book.replace_order(first.order_id, price=price).accepted
    queue = [order.order_id for order in book.get_resting_orders(BUY)]
    assert queue == [first.order_id, second.order_id]
    assert (len(log.events), dict(book.stats)) == before
    assert seen == []


QUANTITY_REGRESSIONS = {
    "fill-residue": [new(1, BUY, 4096.02), new(2, SELL, 2170.16)],
    "exact-fok": [
        new(1, SELL, 9412.35),
        new(2, SELL, 9008.75),
        new(3, SELL, 1661.72),
        new(4, BUY, 20082.82, kind=OrderType.FOK),
    ],
    "over-reduce": [new(1, BUY, 1.0), MarketEvent("reduce", "X", 1, quantity=1.000000000001)],
    "smallest-lot": [new(1, BUY, 1.000000000001), new(2, SELL, 1.0), new(3, SELL, 1e-12)],
}


@pytest.mark.parametrize("name", QUANTITY_REGRESSIONS)
def test_quantity_regressions(name):
    assert_agreement(QUANTITY_REGRESSIONS[name])


def _resting_unit_order(**options):
    book = OrderBook("X", **options)
    return book, book.submit_limit_order(BUY, 1.0, 1.0).order.order_id


def test_replacement_below_the_smallest_lot_keeps_the_original():
    book, order_id = _resting_unit_order()
    assert not book.replace_order(order_id, quantity=5e-13).accepted
    assert book.get_order(order_id).remaining_quantity == 1.0


def test_remainder_below_the_smallest_lot_never_rests():
    book, order_id = _resting_unit_order()
    assert book.reduce_order(order_id, 0.9999999999995)
    assert book.get_order(order_id) is None


def test_dropped_remainders_do_not_add_up_in_the_level_total():
    book = OrderBook("X")
    reduced = [book.submit_limit_order(BUY, 1.0, 1.0).order.order_id for _ in range(3)]
    kept = book.submit_limit_order(BUY, 1.0, 1.0).order.order_id
    for order_id in reduced:
        book.reduce_order(order_id, 0.9999999999995)
    level = book.matching_engine.buy_side.get_best_price_level()
    assert list(level.orders) == [kept]
    assert level.total_quantity == 1.0
    assert not book.submit_fok_order(SELL, 1.0, 1.000000000001).trades
    assert book.get_order(kept).remaining_quantity == 1.0


@pytest.mark.parametrize("submit", ["submit_limit_order", "submit_ioc_order", "submit_fok_order"])
def test_new_orders_below_the_smallest_lot_are_rejected(submit):
    result = getattr(OrderBook("X"), submit)(BUY, 1.0, 5e-13)
    assert not result.accepted
    assert result.rejected_reason == "Order quantity must be positive"


@pytest.mark.parametrize("algorithm,left", [("fifo", 1e-12), ("pro_rata", None)])
def test_only_fifo_keeps_a_remainder_of_one_smallest_lot(algorithm, left):
    book = OrderBook("X", matching_algorithm=algorithm)
    order_id = book.submit_limit_order(BUY, 1.0, 1.0).order.order_id
    assert book.reduce_order(order_id, 0.999999999999)
    order = book.get_order(order_id)
    assert (order.remaining_quantity if order else None) == left


def test_pro_rata_keeps_its_tolerance():
    book, order_id = _resting_unit_order(matching_algorithm="pro_rata")
    assert book.reduce_order(order_id, 1.000000000001)
    assert book.get_order(order_id) is None


def test_reference_agrees_on_prices_beyond_the_tick_grid():
    assert_agreement(
        [
            new(1, BUY, 1.0),
            new(2, BUY, 1.0),
            MarketEvent("replace", "X", 1, price=1e308),
            new(3, BUY, 1.0, price=1e308),
            new(4, SELL, 1.0),
        ]
    )


def test_reference_agrees_under_a_low_precision_decimal_context():
    with localcontext(Context(prec=6)):
        assert_agreement([new(1, BUY, 12345678.91), new(2, SELL, 0.02)])
        assert_agreement([new(1, BUY, 12345678.93), new(2, SELL, 12345678.93, kind=OrderType.FOK)])
