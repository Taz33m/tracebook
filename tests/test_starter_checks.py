from contextlib import closing

from tracebook.conformance.model import (
    ConformanceConfig,
    BookState,
    BookSnapshot,
    RestingOrder,
    TradeFill,
)
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.events import load_market_events
from tracebook.scaffold.checks import cases, fixtures
from tracebook.scaffold.project import publish


def test_generated_cases_reach_the_promised_independent_semantics(tmp_path):
    project = publish(tmp_path / "test", fixtures())
    actual = {}
    for case in cases():
        events = load_market_events(project / case.path)
        assert tuple(events) == case.events
        with closing(ReferenceEngineAdapter(ConformanceConfig())) as ref:
            frames = [ref.apply(e, i) for i, e in enumerate(events, 1)]
            actual[case.name] = (ref.snapshot(), frames[-1].trades, frames[-1].outcome.reason)

    def book(*bids):
        return BookState((BookSnapshot("TEST", bids, ()),))

    older = TradeFill("TEST", 1, 3, "100", "3")
    newer = TradeFill("TEST", 2, 3, "100", "2")
    resting_ask = BookState((BookSnapshot("TEST", (), (RestingOrder(1, "100", "2", 1),)),))
    resting_bid = book(RestingOrder(1, "100", "2", 1))
    ask_after_replace = BookState((BookSnapshot("TEST", (), (RestingOrder(2, "100", "2", 2),)),))
    assert actual == {
        "cross-buy": (resting_ask, (TradeFill("TEST", 2, 1, "100", "1"),), None),
        "cross-sell": (resting_bid, (TradeFill("TEST", 1, 2, "100", "1"),), None),
        "cross-replace": (ask_after_replace, (TradeFill("TEST", 1, 2, "100", "1"),), None),
        "tick-grid": (book(RestingOrder(1, "100", "1", 1)), (), None),
        "limit": (book(RestingOrder(1, "100", "4", 1)), (), None),
        "cancel": (book(RestingOrder(2, "100", "2", 2)), (), None),
        "clear": (book(), (), None),
        "reduce": (book(), (older, newer), None),
        "replace": (book(RestingOrder(1, "100", "2", 1)), (newer, older), None),
        "fifo": (book(), (older, newer), None),
        "reject": (book(), (), "ORDER_NOT_ACTIVE"),
    }


def test_grid_probe_keeps_raw_price_until_the_engine_applies_it():
    probe = next(c for c in cases() if c.name == "tick-grid")
    (event,) = probe.events
    assert event.price == 100.004
    with closing(ReferenceEngineAdapter(ConformanceConfig())) as ref:
        ref.apply(event, 1)
        assert ref.snapshot().books[0].bids[0].price == "100"
