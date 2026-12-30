"""Behavioral controls are local experiments, never a profile qualification."""

from dataclasses import replace

import pytest

from integrations.starter_coverage.controls import CLEAN, Control
from tracebook.conformance import ConformanceConfig, run_conformance
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold.checks import cases


def _check(name, fault):
    events = next(c.events for c in cases() if c.name == name)
    return run_conformance(events, lambda cfg: Control(cfg, ReferenceEngineAdapter, fault))


def test_pass_through_is_neutral_on_all_default_inputs():
    for case in cases():
        assert _check(case.name, CLEAN).conformant
    with pytest.raises(ValueError, match="unknown control"):
        Control(ConformanceConfig(), ReferenceEngineAdapter, "invented")


@pytest.mark.parametrize(
    "fault,path",
    [
        ("opposite-side", "asks"),
        ("missing-owner", "owner"),
        ("sort-by-source", "order_id"),
    ],
)
def test_changed_queue_projection_is_a_semantic_disagreement(fault, path):
    report = _check("replace" if fault == "sort-by-source" else "limit", fault)
    assert not report.conformant and not report.operational_failure
    assert report.divergence is not None and path in report.divergence.path


def test_invalid_snapshot_is_an_operational_error():
    report = _check("limit", "duplicate-resting-row")
    assert report.operational_failure
    assert report.divergence is not None
    assert "duplicate order id" in report.divergence.message


def test_rejection_handling_distinguishes_business_errors_from_malformed_results():
    outcome = _check("reject", "cancel-missing-applied")
    assert not outcome.operational_failure and outcome.divergence is not None
    assert outcome.divergence.category == "outcome"
    malformed = _check("reject", "rejection-with-fill")
    assert malformed.operational_failure and malformed.divergence is not None
    assert "rejected command reported executions" in malformed.divergence.message
    assert _check("reject", "rewrite-rejection-message").conformant


def test_wrong_fill_price_and_order_are_checked_despite_correct_resting_queues():
    for name, fault in (("cross-buy", "incoming-price"), ("fifo", "reverse-fills")):
        report = _check(name, fault)
        assert not report.operational_failure and report.divergence is not None
        assert report.divergence.category == "trades"


def test_native_amendment_can_preserve_quantity_and_still_lose_priority():
    report = _check("reduce", "reduce-as-replace")
    assert report.divergence is not None and not report.operational_failure
    assert report.divergence.event_index == 3
    assert report.divergence.path == "$.state.books[0].bids[0].order_id"
    assert _check("reduce", "partial-reduce-as-replace").conformant


def test_partial_fill_control_does_not_mistake_an_earlier_reduction_for_a_fill():
    buy, peer, reduce, sell = next(c.events for c in cases() if c.name == "reduce")

    def candidate(cfg):
        return Control(cfg, ReferenceEngineAdapter, "partial-reduce-as-replace")

    assert run_conformance((buy, peer, reduce, reduce), candidate).conformant
    partial = replace(sell, quantity=1.0)
    assert run_conformance((buy, peer, partial), candidate).conformant
    report = run_conformance((buy, peer, partial, reduce), candidate)
    assert report.divergence is not None and not report.operational_failure
    assert report.divergence.event_index == 4
    assert report.divergence.path == "$.state.books[0].bids[0].order_id"


def test_stale_id_control_refuses_reuse_without_changing_the_underlying_book():
    events = next(c.events for c in cases(extended=True) if c.name == "duplicate-reuse")
    adapter = Control(ConformanceConfig(), ReferenceEngineAdapter, "retired-id-blocked")
    try:
        for index, event in enumerate(events[:-1], 1):
            adapter.apply(event, index)
        before = adapter.engine.snapshot()
        assert before.order_count == 0
        observed = adapter.apply(events[-1], len(events))
        assert observed.outcome.reason == "DUPLICATE_ORDER_ID"
        assert adapter.engine.snapshot() == adapter.snapshot() == before
        assert observed.state_hash == before.digest()
        next_order = replace(events[-1], order_id=781, timestamp_ns=None)
        adapter.apply(next_order, len(events) + 1)
        assert adapter.times[next_order.symbol, 781] == len(events) + 1
    finally:
        adapter.close()
