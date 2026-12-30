"""Integrity checks for loaded and directly constructed conformance suites."""

from dataclasses import replace

import pytest

from tracebook.conformance import (
    ConformanceError,
    ReferenceEngineAdapter,
    copy_bundled_conformance_suite,
    run_conformance_suite,
)


def test_uncached_case_validates_bytes_before_any_candidate_runs(tmp_path):
    suite = copy_bundled_conformance_suite(tmp_path / "suite")
    first, second = suite.cases[:2]
    # Direct construction and dataclasses.replace both lack a parsed cache.
    stale = replace(second, events_path=first.events_path)

    def unexpected_candidate(_config):
        pytest.fail("a candidate started before every fixture was verified")

    with pytest.raises(ConformanceError, match=f"{second.name} sha256 mismatch"):
        stale.load_events()
    with pytest.raises(ConformanceError, match=f"{second.name} sha256 mismatch"):
        run_conformance_suite(replace(suite, cases=(first, stale)), unexpected_candidate)


def test_uncached_cases_run_the_verified_bytes_even_after_candidate_mutation(tmp_path):
    suite = copy_bundled_conformance_suite(tmp_path / "suite")
    first, second = (replace(case) for case in suite.cases[:2])
    original_events = second.load_events()

    def candidate(config):
        second.events_path.write_bytes(first.events_path.read_bytes())
        return ReferenceEngineAdapter(config)

    report = run_conformance_suite(replace(suite, cases=(first, second)), candidate)
    later = report["cases"][1]
    assert later["events_sha256"] == second.events_sha256
    assert later["report"]["trace"]["event_count"] == len(original_events)
    assert later["report"]["trace"]["sha256"] != report["cases"][0]["report"]["trace"]["sha256"]


def test_an_empty_suite_cannot_report_a_pass_without_a_candidate(tmp_path):
    suite = copy_bundled_conformance_suite(tmp_path / "suite")
    with pytest.raises(ConformanceError, match="at least one case"):
        run_conformance_suite(replace(suite, cases=()), ReferenceEngineAdapter)
