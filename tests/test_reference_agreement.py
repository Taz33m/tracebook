"""Check the reference engine against the exact FIFO specification."""

import pytest

from tests.exact_spec_workloads import BUY, spec_trace
from tracebook.conformance.campaign import generate_campaign_trace, get_campaign_profile
from tracebook.conformance.compare import run_conformance
from tracebook.conformance.exact_spec import ExactSpecAdapter
from tracebook.conformance.model import ConformanceConfig
from tracebook.core.matching_engine import MatchingEngine
from tracebook.core.order import OrderType, SelfTradePolicy
from tracebook.core.orderbook import OrderBook
from tracebook.core.price_level import PriceLevel, PriceLevelManager


def assert_agreement(events, config=None):
    report = run_conformance(events, ExactSpecAdapter, config)
    assert report.conformant, report.divergence.to_dict()
    assert report.compared_events == len(events)


@pytest.mark.parametrize("profile", ["fifo-limit-v1", "fifo-full-v1", "fifo-partial-fill-v1"])
def test_reference_agrees_on_campaign_profiles(profile):
    config = get_campaign_profile(profile).config
    for seed in range(5):
        assert_agreement(generate_campaign_trace(profile, seed, 200), config)


@pytest.mark.parametrize("policy", list(SelfTradePolicy), ids=lambda policy: policy.name)
@pytest.mark.parametrize("kind", ["halves", "tenths"])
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
