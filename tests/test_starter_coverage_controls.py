"""Behavioral controls are local experiments, never a profile qualification."""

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
