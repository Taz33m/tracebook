"""A passing count alone cannot establish that no new cases failed."""

from dataclasses import replace

import pytest

from tracebook.conformance import Outcome, ReferenceEngineAdapter
from tracebook.conformance.revisions import RevisionCase, compare_case
from tracebook.events import MarketEvent


def trace(name, *ids):
    return RevisionCase(
        name,
        tuple(
            MarketEvent.from_mapping(
                dict(op="new", symbol="X", order_id=i, price=100, side="BUY", quantity=1)
            )
            for i in ids
        ),
    )


def rejects(target):
    class Adapter(ReferenceEngineAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            if event.order_id == target:
                return replace(observation, outcome=Outcome("rejected", "INVALID_ORDER"))
            return observation

    return Adapter


@pytest.mark.parametrize(
    "before,after,status",
    [
        (0, 0, "pass"),
        (1, 0, "fixed"),
        (0, 1, "regression"),
        (1, 1, "same_failure"),
        (1, 2, "changed_failure"),
    ],
)
def test_both_runs_can_reach_different_first_differences(before, after, status):
    pair = compare_case(trace("two", 1, 2, 3), rejects(before), rejects(after))
    assert pair.status == status
    assert pair.baseline.report.compared_events == (before or 3)
    assert pair.candidate.report.compared_events == (after or 3)
    assert pair.to_dict()["baseline"]["trace"] == pair.to_dict()["candidate"]["trace"]


def test_shutdown_error_cannot_turn_a_disagreement_into_a_fix():
    class Broken(rejects(1)):
        def close(self):
            raise ValueError("cannot confirm finish")

    pair = compare_case(trace("one", 1), Broken, ReferenceEngineAdapter)
    assert pair.status == "unmeasured"
    assert pair.baseline.report.divergence.close_error
    assert pair.candidate.report.conformant


def test_same_path_and_trigger_can_hide_changed_evidence():
    class Other(rejects(1)):
        def apply(self, event, index):
            return replace(super().apply(event, index), state_hash="0" * 64)

    pair = compare_case(trace("state", 1), rejects(1), Other)
    assert pair.baseline.report.divergence == pair.candidate.report.divergence
    assert pair.status == "changed_failure"
    change = pair.to_dict()["failure_change"]
    assert change["path"] == "$.observation.state_hash"
    assert change["candidate"] == "0" * 64 and change["baseline"] != "0" * 64


def test_diagnostic_wording_and_version_do_not_change_semantics():
    class Wordy(rejects(1)):
        def apply(self, event, index):
            value = super().apply(event, index)
            return replace(value, outcome=replace(value.outcome, message="alternate wording"))

    pair = compare_case(trace("message", 1), rejects(1), lambda c: Wordy(c, engine_version="new"))
    assert pair.status == "same_failure"
    assert pair.to_dict()["failure_change"] is None
