"""Regression checks for candidate-independent campaign evidence."""

from dataclasses import replace

from tracebook.conformance import (
    ConformanceConfig,
    generate_campaign_trace,
    measure_semantic_coverage,
)


def test_independent_candidate_runs_cannot_jointly_claim_multiple_symbol_support():
    first = generate_campaign_trace("fifo-limit-v1", seed=0, event_count=1)[0]
    alpha = replace(first, symbol="ALPHA")
    beta = replace(first, symbol="BETA")
    rejected = replace(beta, op="cancel", order_id=777, side=None, price=None, quantity=None)
    paired = ("multiple-symbols",)
    coverage = measure_semantic_coverage([[alpha, rejected], [beta]], ConformanceConfig(), paired)

    assert coverage.symbols == ("ALPHA", "BETA")
    assert coverage.evidence["multiple-symbols"] == 0
    assert coverage.uncovered_capabilities == paired
    assert coverage.rejection_reasons["ORDER_NOT_ACTIVE"] == 1


def test_multiple_symbol_evidence_counts_symbols_exercised_together_only():
    first = generate_campaign_trace("fifo-limit-v1", seed=0, event_count=1)[0]
    alpha, beta, other = (replace(first, symbol=name) for name in ("ALPHA", "BETA", "OTHER"))
    coverage = measure_semantic_coverage(
        [[alpha, beta], [other]], ConformanceConfig(), ("multiple-symbols",)
    )
    assert coverage.symbols == ("ALPHA", "BETA", "OTHER")
    assert coverage.evidence["multiple-symbols"] == 2
    assert coverage.covered_capabilities == ("multiple-symbols",)


def test_rejected_or_ineffective_replacement_is_not_a_fifo_probe():
    first, second, reduction, replacement, taker = generate_campaign_trace("fifo-limit-v1", 42, 5)
    rejected = [first, second, replace(reduction, quantity=5.0), replacement, taker]
    # The duplicate is rejected even though the final maker order is plausible.
    duplicate = [first, first, second, reduction, replacement, taker]
    coverage = measure_semantic_coverage(
        [rejected, duplicate], ConformanceConfig(), ("fifo-price-time-priority",)
    )
    assert coverage.trade_events == 2
    assert coverage.queue_priority_probes == 0
    assert coverage.uncovered_capabilities == ("fifo-price-time-priority",)


def test_continuation_probe_requires_a_fill_on_the_competing_maker():
    probe = generate_campaign_trace("fifo-partial-fill-v1", 42, 4)
    # The unrelated better price absorbs the entire first taker.
    better = replace(probe[0], order_id=1, price=99.0, quantity=2.0)
    coverage = measure_semantic_coverage(
        [[better, *probe]], ConformanceConfig(), ("fifo-price-time-priority",)
    )
    assert coverage.trade_events == 2
    assert coverage.queue_priority_probes == 0


def test_priority_coverage_requires_two_resting_competitors_and_fifo_matching():
    from tracebook.core.order import OrderType

    probe = generate_campaign_trace("fifo-partial-fill-v1", 42, 4)
    family = ("fifo-price-time-priority",)
    no_competitor = [probe[0], replace(probe[1], order_type=OrderType.IOC), *probe[2:]]
    assert (
        measure_semantic_coverage(
            [no_competitor], ConformanceConfig(), family
        ).uncovered_capabilities
        == family
    )
    assert (
        measure_semantic_coverage(
            [probe], ConformanceConfig(matching_algorithm="pro_rata"), family
        ).uncovered_capabilities
        == family
    )
