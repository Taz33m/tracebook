"""Keep depth workloads bounded, orthogonal and independent of the doctor suite."""

import pytest

from tracebook.scaffold.checks import cases
from tracebook.scaffold.depth._cases import MAXIMUM, plan


def test_depth_prices_improve_both_sides_and_hold_single_price_queues_constant():
    runs = plan(3, 4)
    assert [run.name for run in runs] == [
        "bids-levels",
        "asks-levels",
        "bids-orders",
        "asks-orders",
    ]
    assert [[e.price for e in run.events()] for run in runs] == [
        [100, 100.25, 100.5],
        [100, 99.75, 99.5],
        [100] * 4,
        [100] * 4,
    ]
    for run, longer in zip(runs, plan(MAXIMUM, MAXIMUM)):
        assert longer.events()[: run.limit] == run.events()
        assert min(e.price for e in longer.events()) > 0
        assert all(e.side == run.side and e.quantity == 1 for e in run.events())
        assert len({e.order_id for e in longer.events()}) == MAXIMUM
        assert run.events()[0].order_id > run.events()[1].order_id
    assert (len(cases()), len(cases(extended=True))) == (11, 21)


@pytest.mark.parametrize("bad", [-1, 0, MAXIMUM + 1, True, 1.0, "12", None])
def test_depth_limits_are_strict(bad):
    with pytest.raises(ValueError, match="levels"):
        plan(bad, 1)
    with pytest.raises(ValueError, match="orders"):
        plan(1, bad)


def test_side_local_controls_limit_reads_without_removing_resting_orders():
    from integrations.adapter_depth.control import Control
    from tracebook.conformance import ConformanceConfig

    control = Control(ConformanceConfig(), levels=2, orders=1, side="BUY")
    levels, asks, orders, _ = plan(3, 3)
    for i, event in enumerate(levels.events(), 1):
        control.apply(event, i)
    assert [r.order_id for r in control.snapshot().books[0].bids] == [998, 999]
    assert len(control.live) == 3
    with pytest.raises(ValueError, match="one symbol and one side"):
        control.apply(asks.events()[0], 4)
    queue = Control(ConformanceConfig(), orders=1)
    for i, event in enumerate(orders.events(), 1):
        queue.apply(event, i)
    assert [r.order_id for r in queue.snapshot().books[0].bids] == [1000]
    assert len(queue.live[100]) == 3


def test_measure_records_first_different_order_and_highest_confirmed_depth():
    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth._measure import measure

    for run in plan(7, 6):
        row, engine = measure(run, lambda config: Control(config, levels=3))
        assert engine == Control.metadata
        if run.dimension == "levels":
            assert row["status"] == "different"
            assert (row["first_failure"], row["last_pass"], row["attempted"]) == (4, 3, 4)
            assert row["divergence"]["path"] == f"$.state.books[0].{run.queue}"
            assert row["observed"] == {"levels": 3, "orders": 3}
        else:
            assert row["status"] == "pass" and row["last_pass"] == 6
            assert row["first_failure"] is None
            assert row["observed"] == {"levels": 1, "orders": 6}


def test_exact_missing_tail_reports_the_oldest_level_or_newest_fifo_order():
    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth._measure import measure

    for run in plan(8, 8):
        row, _ = measure(run, lambda config: Control(config, levels=3, orders=4))
        assert row["reason"] == "missing_tail"
        if run.dimension == "levels":
            assert row["missing"] == {"order_id": 1000, "price": 100}
            assert row["last_pass"] == 3
        else:
            assert row["missing"] == {"order_id": 996, "price": 100}
            assert row["last_pass"] == 4


def test_unknown_market_or_changed_prefix_never_looks_like_a_depth_limit():
    from dataclasses import replace

    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth._measure import measure

    class Wrong(Control):
        def books(self):
            for book in super().books():
                if len(self.live) > 2:
                    if wrong_symbol:
                        book = replace(book, symbol="OTHER")
                    else:
                        book = replace(book, asks=book.asks[::-1])
                yield book

    for wrong_symbol in (True, False):
        row, _ = measure(plan(4, 1)[1], lambda config: Wrong(config, levels=2))
        assert row["first_failure"] == 3
        assert row["reason"] == "other_difference" and "missing" not in row


def test_no_successful_baseline_never_implies_a_zero_depth_limit():
    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth._measure import measure

    row, _ = measure(plan(5, 3)[0], lambda config: Control(config, levels=0))
    assert row["last_pass"] is None and row["first_failure"] == 1
    assert row["reason"] == "initial_difference" and "missing" not in row


def test_probe_uses_fresh_candidates_and_continues_after_semantic_differences():
    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth import probe

    opened, closed = [], []

    class Engine(Control):
        def __init__(self, config):
            super().__init__(config, levels=3, orders=5, side="SELL")
            opened.append(self)

        def close(self):
            closed.append(self)

    report = probe(Engine, levels=6, orders=9)
    assert len(opened) == 4 and opened == closed
    assert report["passed"] == report["different"] == 2
    assert report["errors"] == 0 and report["skipped"] == []
    assert [row["last_pass"] for row in report["checks"]] == [6, 3, 9, 5]
    assert [row["first_failure"] for row in report["checks"]] == [None, 4, None, 6]
    assert report["engine"] == Control.metadata.to_dict()


def test_probe_validates_every_limit_before_first_launch_and_avoids_retrying_timeouts():
    from tracebook.scaffold.depth import probe

    starts = []

    def launch(config):
        starts.append(config)
        raise TimeoutError("handshake timed out")

    with pytest.raises(ValueError, match="orders"):
        probe(launch, orders=257)
    assert not starts
    report = probe(launch)
    assert len(starts) == 1
    assert report["passed"] == report["different"] == 0
    assert report["engine"] is None and report["errors"] == 1
    assert report["skipped"] == ["asks-levels", "bids-orders", "asks-orders"]
    row = report["checks"][0]
    assert row["phase"] == "start" and row["reason"] == "timeout"
    assert row["attempted"] == 0
    assert row["last_pass"] is row["first_failure"] is None


def test_summary_reports_only_measured_bounds_without_guessing_a_root_cause():
    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth import probe, render

    report = probe(lambda config: Control(config, levels=3), levels=7, orders=5)
    text = render(report)
    assert report["checks"][0]["cause"] == "unknown"
    assert "last pass 3  requested 7  first failure at event 4" in text
    assert "missing order 1000 at 100" in text and "Cause unknown" in text
    assert "$.state.books[0].asks" in text and "expected 4  observed 3" in text
    assert "last pass 5  requested 5" in text
    assert "only the tested range" in text


def test_summary_distinguishes_a_failed_launch_from_a_failed_baseline():
    from integrations.adapter_depth.control import Control
    from tracebook.scaffold.depth import probe, render

    def broken(config):
        raise TimeoutError("engine unavailable")

    launch = render(probe(broken))
    assert "Timeout during start" in launch and "engine unavailable" in launch
    assert "Not measured" in launch and "first failure at event" not in launch
    early = render(probe(lambda config: Control(config, orders=0)))
    assert "No passing baseline" in early and "last pass none" in early
