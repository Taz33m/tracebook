"""Verify the full protocol snapshot even if compact event reports appear conformant."""

from dataclasses import replace

import pytest

from integrations.adapter_depth.control import Control
from tracebook.conformance import ConformanceConfig, run_conformance
from tracebook.scaffold.depth._cases import plan
from tracebook.scaffold.depth._sample import Reader


def test_probe_takes_exactly_one_explicit_read_per_insertion():
    class Counting(Control):
        reads = 0

        def snapshot(self):
            self.reads += 1
            return super().snapshot()

    engine = Counting(ConformanceConfig())
    run = plan(8, 5)[0]
    result = run_conformance(run.events(), lambda config: Reader(engine))
    assert result.conformant
    # The control also reads once to calculate its compact observation.
    assert engine.reads == run.limit * 2


@pytest.mark.parametrize("wrong", ["count", "hash"])
def test_snapshot_only_inconsistency_is_detected_at_the_first_bad_read(wrong):
    class Inconsistent(Control):
        def apply(self, event, index):
            self.levels = None
            result = super().apply(event, index)
            self.levels = 2
            if index == 3 and wrong == "hash":
                return replace(result, resting_order_count=2)
            return result

    reader = Reader(Inconsistent(ConformanceConfig()))
    result = run_conformance(plan(6, 1)[0].events(), lambda config: reader)
    assert result.operational_failure and result.compared_events == 3
    assert reader.inconsistent and reader.phase == "snapshot"
    assert ("state_hash" if wrong == "hash" else "reports 3 orders") in result.divergence.message


@pytest.mark.parametrize("phase", ["event", "snapshot", "close"])
def test_timeouts_report_the_failing_protocol_phase_and_completed_depth(phase):
    from tracebook.scaffold.depth._measure import measure

    class Stall(Control):
        def apply(self, event, index):
            if phase == "event" and index == 3:
                raise TimeoutError("apply hung")
            return super().apply(event, index)

        def snapshot(self):
            if phase == "snapshot" and len(self.live) == 3:
                # Allow the compact observation to succeed once.
                if getattr(self, "reported", False):
                    raise TimeoutError("snapshot hung")
                self.reported = True
            return super().snapshot()

        def close(self):
            if phase == "close":
                raise TimeoutError("shutdown hung")

    row, _ = measure(plan(6, 1)[0], Stall)
    assert row["status"] == "error" and row["reason"] == "timeout" and row["phase"] == phase
    assert row["last_pass"] == (6 if phase == "close" else 2)
    assert row["first_failure"] == (None if phase == "close" else 3)


def test_rejection_is_seen_before_a_broken_snapshot_and_a_failed_close_takes_precedence():
    from tracebook.scaffold.depth._measure import measure
    from tracebook.scaffold.runtime import rejected

    class Refuse(Control):
        def apply(self, event, index):
            if index < 3:
                return super().apply(event, index)
            return replace(super().apply(event, index), outcome=rejected("INVALID_ORDER").outcome)

        def close(self):
            if fail_close:
                raise ValueError("native close failure")

    for fail_close in (False, True):
        row, _ = measure(plan(6, 1)[0], Refuse)
        assert row["status"] == ("error" if fail_close else "different")
        assert row["reason"] == ("close_error" if fail_close else "other_difference")
        assert row["divergence"]["category"] == "outcome" and row["observed"] is None
        assert row["first_failure"] == 3 and row["last_pass"] == 2


@pytest.mark.parametrize("field", ["revision", "snapshot_id", "name", "version", "language"])
def test_changed_candidate_identity_stops_before_another_measurement(field):
    from tracebook.scaffold.depth import probe

    closed = []

    class Changing(Control):
        def __init__(self, config):
            super().__init__(config)
            if closed:
                self.metadata = replace(self.metadata, **{field: "different"})

        def close(self):
            closed.append(len(self.live))

    report = probe(Changing, levels=4, orders=2)
    assert closed == [4, 0]
    assert report["passed"] == report["errors"] == 1
    assert report["checks"][1]["reason"] == "identity_changed"
    assert report["checks"][1]["first_failure"] is None
    assert report["skipped"] == ["bids-orders", "asks-orders"]
