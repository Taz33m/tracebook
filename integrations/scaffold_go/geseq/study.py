"""Comparable observations of two translations on one pinned geseq engine."""

from __future__ import annotations

from tracebook.conformance import run_qualification
from tracebook.scaffold.checks import cases
from tracebook.scaffold.doctor import diagnose

from .build import Candidate

PROFILES = ("fifo-limit-v1", "fifo-decimal-v1", "fifo-partial-fill-v1")


def starter_checks(candidate: Candidate) -> dict:
    """Score the standard prefix and the combined battery without counting it twice."""
    result = diagnose(candidate.project, candidate.factory, extended=True)
    rows = result["checks"]
    if [row["name"] for row in rows] != [case.name for case in cases(extended=True)]:
        raise ValueError("incomplete starter diagnosis")
    for row in rows:
        if row["status"] != "pass":
            raise ValueError(f"starter failed for {candidate.version}: {row}")
    if result["engine"]["version"] != candidate.version:
        raise ValueError("unexpected candidate version")
    return {
        "engine": result["engine"],
        "go_lines": candidate.lines,
        "default": len(cases()),
        "combined": len(rows),
    }


def qualification(candidate: Candidate, profile: str) -> dict:
    run = run_qualification(
        candidate.factory,
        profile,
        suite_version="v2",
        seed=42,
        traces=25,
        events_per_trace=200,
        max_minimize_runs=100,
    )
    data = run.to_dict()
    if not run.qualified or data["candidate_engine"]["version"] != candidate.version:
        raise ValueError(f"unclean {profile} result for {candidate.version}: {data}")
    campaign = data["campaign"]
    coverage = campaign["semantic_coverage"]
    return {
        "suite_hash": data["suite"]["suite_hash"],
        "selected_cases": data["suite"]["selected_cases"],
        "campaign_id": campaign["campaign_id"],
        "trace_sha256": [row["trace_sha256"] for row in campaign["traces"]],
        "generated_events": campaign["generated_events"],
        "candidate_runs": data["candidate_runs"],
        "covered": coverage["covered_count"],
        "expected": coverage["expected_count"],
    }
