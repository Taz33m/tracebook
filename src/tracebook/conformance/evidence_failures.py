"""Check diagnostic reports left by a stopped pair without certifying them."""

from __future__ import annotations

from importlib import resources

from .evidence import (
    _StoppedRun,
    _content_id,
    _expected_workload,
    _positive_integer,
    _validate_candidate_metadata,
)
from .junit import render_junit
from .model import ConformanceError, PinnedCandidateIdentity, first_difference
from .qualification import _json_bytes
from .suite import load_conformance_suite


def _checked_divergence(report: dict, events: list) -> dict:
    count = _positive_integer(report["compared_events"], "compared_events")
    drift = report["divergence"]
    if (
        count > len(events)
        or not isinstance(drift, dict)
        or type(drift.get("event_index")) is not int
        or drift["event_index"] != count
        or first_difference(events[count - 1].to_dict(), drift.get("event")) is not None
        or drift.get("category") not in ("protocol", "outcome", "book_state", "trades")
        or not all(isinstance(drift.get(key), str) for key in ("kind", "path", "message"))
        or not {"reference", "candidate", "snapshot_error"} <= drift.keys()
    ):
        raise ConformanceError("recorded divergence does not match the workload event")
    return drift


def _fixed_cases(report: dict, oracle: dict, version: str) -> int:
    suite = oracle["suite"]["report"]
    actual = report["suite"]["report"]["cases"]
    fixture = resources.files("tracebook.conformance.fixtures").joinpath(version)
    with resources.as_file(fixture) as directory:
        cases = {case.name: case for case in load_conformance_suite(directory).cases}
    failures = 0
    for observed, expected in zip(actual, suite["cases"]):
        case = observed["report"]
        if case["conformant"] is False:
            drift = _checked_divergence(case, cases[expected["name"]].load_events())
            target = expected["report"]
            target.update(
                conformant=False, compared_events=case["compared_events"], divergence=drift
            )
            if (
                case["final_state_hash"] is None
                or drift["event_index"] < target["trace"]["event_count"]
            ):
                target["final_state_hash"] = None
            failures += 1
    if failures:
        passed = suite["case_count"] - failures
        suite.update(conformant=False, conformant_cases=passed)
        oracle["checks"]["fixed_cases"].update(passed=passed, complete=False)
    return failures


def check_failure(stop: _StoppedRun, plan: dict) -> None:
    """Check the workload and projections. The candidate's claims remain unverified."""
    report = stop.report
    identity = PinnedCandidateIdentity.from_dict(plan["candidate"])
    _validate_candidate_metadata(report.get("candidate_engine"), identity, stop.run_id)
    try:
        oracle = _expected_workload(report, stop.run_id)
        failures = _fixed_cases(report, oracle, plan["qualification"]["suite_version"])
        if not failures:
            raise ConformanceError("stopped qualification has no supported failure")
        oracle["qualified"] = False
        suite = oracle["suite"]
        oracle["qualification_id"] = _content_id(
            {
                "qualification_version": oracle["qualification_version"],
                "profile": oracle["profile"],
                "suite_id": suite["suite_id"],
                "suite_hash": suite["suite_hash"],
                "selected_cases": suite["selected_cases"],
                "suite_report": suite["report"],
                "campaign": oracle["campaign"],
            }
        )
        mismatch = first_difference(oracle, report)
        if mismatch:
            raise ConformanceError(f"stopped qualification differs at {mismatch['path']}")
        projections = {
            "qualification.json": _json_bytes(report),
            "campaign.json": _json_bytes(report["campaign"]),
            "suite.json": _json_bytes(report["suite"]["report"]),
            "qualification.xml": render_junit(report).encode(),
        }
        for name, content in projections.items():
            if stop.contents[name] != content:
                raise ConformanceError(f"stopped qualification has inconsistent {name}")
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ConformanceError("invalid stopped qualification structure") from exc
