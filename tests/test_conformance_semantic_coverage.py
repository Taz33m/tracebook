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
