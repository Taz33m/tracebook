import pytest

from integrations.starter_coverage.controls import BINDING, CLEAN, EXCLUDED, RUNTIME
from integrations.starter_coverage.study import measure
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold.checks import cases


def test_observe_the_original_blind_spots_before_designing_new_cases():
    report = measure(cases(), ReferenceEngineAdapter)
    assert len(report["cases"]) == 11
    assert report["binding"]["detected"] == [
        "opposite-side",
        "missing-owner",
        "sort-by-source",
        "incoming-price",
        "reverse-fills",
        "cancel-missing-applied",
        "reduce-as-replace",
    ]
    assert report["binding"]["total"] == len(BINDING) == 27
    assert len(report["binding"]["escaped"]) == 20
    assert report["runtime"]["detected"] == list(RUNTIME)
    assert not report["runtime"]["escaped"]
    assert all(not report["evidence"][key] for key in EXCLUDED)
    assert CLEAN not in report["evidence"]
    assert report["evidence"]["incoming-price"]["cross-buy"] == {
        "event": 2,
        "path": "$.observation.trades[0].price",
        "category": "trades",
    }


def test_a_failing_positive_control_invalidates_the_measurement():
    class Empty(ReferenceEngineAdapter):
        def snapshot(self):
            from tracebook.conformance.model import BookState

            return BookState()

    with pytest.raises(ValueError, match="unclean baseline for limit"):
        measure(cases()[:1], Empty)


def test_prevent_unrelated_failures_from_improving_control_counts():
    counter = iter(range(100))

    def changing(config):
        return ReferenceEngineAdapter(config, engine_version="2" if next(counter) > 1 else "1")

    with pytest.raises(ValueError, match="engine identity changed"):
        measure(cases()[:1], changing)


def test_no_empty_or_duplicated_case_results():
    for bad in ((), cases()[:1] * 2):
        with pytest.raises(ValueError, match="distinct cases"):
            measure(bad, ReferenceEngineAdapter)
