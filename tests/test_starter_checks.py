from contextlib import closing

from tracebook.conformance.model import ConformanceConfig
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
            remaining = [o.order_id for b in ref.snapshot().books for o in b.bids]
        actual[case.name] = (
            remaining,
            [(t.buy_order_id, t.quantity) for t in frames[-1].trades],
            frames[-1].outcome.reason,
        )
    assert actual == {
        "tick-grid": ([1], [], None),
        "limit": ([1], [], None),
        "cancel": ([2], [], None),
        "clear": ([], [], None),
        "reduce": ([], [(1, "3"), (2, "2")], None),
        "replace": ([1], [(2, "2"), (1, "3")], None),
        "fifo": ([], [(1, "3"), (2, "2")], None),
        "reject": ([], [], "ORDER_NOT_ACTIVE"),
    }


def test_grid_probe_keeps_raw_price_until_the_engine_applies_it():
    probe = next(c for c in cases() if c.name == "tick-grid")
    (event,) = probe.events
    assert event.price == 100.004
    with closing(ReferenceEngineAdapter(ConformanceConfig())) as ref:
        ref.apply(event, 1)
        assert ref.snapshot().books[0].bids[0].price == "100"
