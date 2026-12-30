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
