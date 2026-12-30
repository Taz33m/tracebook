"""Check diagnostic reports left by a stopped pair without certifying them."""

from __future__ import annotations

from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Sequence

from ..events import MarketEvent
from ..events.market_replay import _load_market_events_bytes
from .campaign import (
    CampaignFailure,
    CampaignResult,
    CampaignTraceResult,
    generate_campaign_trace,
    get_campaign_profile,
)
from .classification import failure_signature, preserves_failure_signature
from .compare import ConformanceReport, Divergence, run_conformance
from .evidence import (
    _StoppedRun,
    _content_id,
    _expected_workload,
    _load_json_object,
    _positive_integer,
    _validate_candidate_metadata,
)
from .junit import render_junit
from .minimize import MinimizationResult
from .model import (
    ConformanceError,
    PinnedCandidateIdentity,
    first_difference,
    EngineMetadata,
    canonical_event_jsonl_line,
)
from .reference import ReferenceEngineAdapter
from .semantic_coverage import measure_semantic_coverage
from .qualification import QualificationResult, _json_bytes
from .suite import load_conformance_suite


def _checked_divergence(report: dict, events: Sequence[MarketEvent]) -> dict:
    # A final snapshot or shutdown failure can reproduce with no input events.
    count = report["compared_events"]
    drift = report["divergence"]
    if (
        type(count) is not int
        or not (int(bool(events)) <= count <= len(events))
        or not isinstance(drift, dict)
        or type(drift.get("event_index")) is not int
        or drift["event_index"] != count
        or first_difference(events[count - 1].to_dict() if events else None, drift.get("event"))
        is not None
        or drift.get("category") not in ("protocol", "outcome", "book_state", "trades")
        or not all(isinstance(drift.get(key), str) for key in ("kind", "path", "message"))
        or not {"reference", "candidate", "snapshot_error"} <= drift.keys()
    ):
        raise ConformanceError("recorded divergence does not match the workload event")
    if (
        any(
            value is not None and (not isinstance(value, str) or not value)
            for value in (drift.get("snapshot_error"), drift.get("close_error"))
        )
        or first_difference(Divergence(**drift).to_dict(), drift) is not None
    ):
        raise ConformanceError("invalid recorded divergence details")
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


def _generated_failure(stop: _StoppedRun, oracle: dict) -> dict:
    """Rebuild the stopped campaign and its reductions from the pinned trace seeds."""
    data = stop.contents
    settings = oracle["campaign"]
    profile = get_campaign_profile(settings["profile"]["name"])
    engine = EngineMetadata.from_dict(oracle["candidate_engine"])
    suite = oracle["suite"]
    producer = EngineMetadata.from_dict(suite["report"]["cases"][0]["report"]["reference_engine"])
    count = _positive_integer(stop.report["campaign"]["completed_traces"], "completed_traces")
    if count > settings["requested_traces"]:
        raise ConformanceError("stopped campaign exceeds trace budget")

    def read(name: str) -> dict:
        return _load_json_object(Path(name), "failure report", contents=data[name])

    def report_for(events: tuple[MarketEvent, ...], recorded: dict) -> ConformanceReport:
        drift = _checked_divergence(recorded, events)
        reference = run_conformance(events, ReferenceEngineAdapter, profile.config)
        trace_name = recorded["trace"]["name"]
        if trace_name not in (None, f"campaign:{profile.name}:{count}"):
            raise ConformanceError("unexpected campaign failure trace name")
        if recorded["final_state_hash"] is not None and drift["event_index"] != len(events):
            raise ConformanceError("unexpected terminal hash for incomplete trace")
        return replace(
            reference,
            candidate_engine=engine,
            reference_engine=producer,
            trace_name=trace_name,
            compared_events=drift["event_index"],
            conformant=False,
            divergence=Divergence(**drift),
            final_state_hash=(
                reference.final_state_hash if recorded["final_state_hash"] is not None else None
            ),
        )

    traces = []
    for item in settings["traces"][:count]:
        events = generate_campaign_trace(profile, item["seed"], item["event_count"])
        if item["index"] == count:
            size = _positive_integer(
                stop.report["campaign"]["traces"][-1]["compared_events"], "compared_events"
            )
            original = events[:size]
            observed = report_for(original, read("failure/original-report.json"))
            if observed.trace_name is None or observed.compared_events != size:
                raise ConformanceError("original report differs from the failing prefix")
        else:
            observed = run_conformance(events, ReferenceEngineAdapter, profile.config)
        traces.append(CampaignTraceResult(item["index"], item["seed"], events, observed))

    metadata = read("failure/minimization.json")
    reduced = tuple(_load_market_events_bytes(data["reduced.jsonl"], ".jsonl"))
    remaining = iter(original)
    if not all(event in remaining for event in reduced):
        raise ConformanceError("reduction is not a subsequence of the failing prefix")
    minimized = report_for(reduced, metadata["conformance_report"])
    target = failure_signature(original, observed)
    if target is None or not preserves_failure_signature(
        target, failure_signature(reduced, minimized)
    ):
        raise ConformanceError("reduction changed the failure signature")
    runs = _positive_integer(metadata["runs"], "minimization runs")
    budget = settings["max_minimize_runs"]
    if (
        runs > budget
        or type(metadata["one_minimal"]) is not bool
        or (not metadata["one_minimal"] and runs < budget)
    ):
        raise ConformanceError("invalid campaign minimization budget or claim")
    minimum = metadata["one_minimal"]
    reduction = MinimizationResult(
        reduced,
        len(original),
        runs,
        target.category,
        minimum,
        runs == budget and not minimum,
        minimized,
        max_runs=budget,
    )
    failure = CampaignFailure(traces[-1], original, observed, reduction, target.failure_class)
    coverage = measure_semantic_coverage(
        [trace.events[: trace.report.compared_events] for trace in traces],
        profile.config,
        profile.capabilities,
    )
    campaign = CampaignResult(
        profile,
        settings["seed"],
        settings["requested_traces"],
        settings["events_per_trace"],
        budget,
        engine,
        tuple(traces),
        failure,
        coverage,
    )
    original_bytes = b"".join(map(canonical_event_jsonl_line, original))
    reduced_bytes = b"".join(map(canonical_event_jsonl_line, reduced))
    projections = {
        "original.jsonl": original_bytes,
        "failure/original.jsonl": original_bytes,
        "reduced.jsonl": reduced_bytes,
        "failure/minimized.jsonl": reduced_bytes,
        "failure/original-report.json": _json_bytes(observed.to_dict()),
        "failure/minimization.json": _json_bytes(reduction.to_dict()),
        "failure.json": _json_bytes(campaign.failure_bundle_dict()),
    }
    for name, content in projections.items():
        if data[name] != content:
            raise ConformanceError(f"inconsistent failure artifact {name}")
    return QualificationResult(
        profile,
        suite["suite_id"],
        suite["suite_hash"],
        tuple(suite["selected_cases"]),
        suite["report"],
        campaign,
    ).to_dict()


def check_failure(stop: _StoppedRun, plan: dict) -> None:
    """Check the workload and projections. The candidate's claims remain unverified."""
    report = stop.report
    identity = PinnedCandidateIdentity.from_dict(plan["candidate"])
    _validate_candidate_metadata(report.get("candidate_engine"), identity, stop.run_id)
    try:
        oracle = _expected_workload(report, stop.run_id)
        failures = _fixed_cases(report, oracle, plan["qualification"]["suite_version"])
        if report["campaign"].get("failure") is not None:
            oracle = _generated_failure(stop, oracle)
        elif not failures:
            raise ConformanceError("stopped qualification has no supported failure")
        else:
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
