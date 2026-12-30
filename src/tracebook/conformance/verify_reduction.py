"""Rebuild a paired minimization receipt from explicit, caller-selected adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..events import MarketEvent
from .compare import run_conformance
from .minimize import MinimizationResult, DEFAULT_MINIMIZE_RUNS, minimize_failing_trace
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    ConformanceConfig,
    ConformanceError,
    first_difference,
    trace_sha256,
)
from .protocol import AdapterFactory, decode_frame, matches_counter


def _object(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ConformanceError(f"expected {name} object in reduction report")
    return value


def _deletion_audit(
    result: MinimizationResult,
    candidate: AdapterFactory,
    control: AdapterFactory,
) -> dict:
    """Test the broader predicate of any semantic difference between the builds."""
    if result.control is None:
        raise ConformanceError("a passing control is required for deletion checks")
    survivors = []
    for i in range(len(result.events)):
        trial = result.events[:i] + result.events[i + 1 :]
        old = run_conformance(trial, candidate, result.report.config)
        new = run_conformance(trial, control, result.report.config)
        if old.operational_failure or new.operational_failure:
            raise ConformanceError(f"adapter failed when deleting event {i+1}")
        if (
            old.candidate_engine != result.report.candidate_engine
            or new.candidate_engine != result.control.reduced.candidate_engine
        ):
            raise ConformanceError(f"engine metadata changed when deleting event {i+1}")
        if old.conformant != new.conformant:
            failed = new if old.conformant else old
            if failed.divergence is None:
                raise ConformanceError(f"missing divergence when deleting event {i+1}")
            survivors.append(
                {
                    "removed_event": i + 1,
                    "failing_side": "control" if old.conformant else "candidate",
                    "category": failed.divergence.category,
                    "path": failed.divergence.path,
                    "trace_sha256": old.trace_hash,
                }
            )
    return {
        "checked": len(result.events),
        "separating_deletions": survivors,
        "one_minimal_for_any_difference": not survivors,
    }


def verify_reduction(
    original: Sequence[MarketEvent],
    reduced: Sequence[MarketEvent],
    report_path: Path,
    candidate_factory: AdapterFactory,
    control_factory: AdapterFactory,
    max_runs: int = DEFAULT_MINIMIZE_RUNS,
    *,
    audit_deletions: bool = False,
) -> dict:
    """Verify both hashes before running any subprocess, then compare all derived fields."""
    saved = _object(decode_frame(report_path.expanduser().read_text(encoding="utf-8")), "report")
    if saved.get("artifact_type") != "tracebook.conformance.minimization" or not matches_counter(
        saved.get("schema_version"), ARTIFACT_SCHEMA_VERSION
    ):
        raise ConformanceError("expected a v1 minimization report")
    budget = saved.get("max_runs")
    if type(budget) is not int or not 1 <= budget <= max_runs:
        raise ConformanceError("saved budget must be positive and within --max-runs")
    if audit_deletions and len(reduced) > max_runs:
        raise ConformanceError("deletion audit exceeds --max-runs per side")
    control = _object(saved.get("control"), "control")
    for key, trace in (("original", original), ("reduced", reduced)):
        nested = _object(_object(control.get(key), key).get("trace"), "trace")
        if nested.get("sha256") != trace_sha256(trace) or not matches_counter(
            nested.get("event_count"), len(trace)
        ):
            raise ConformanceError(f"{key} trace does not match the control report")

    report = _object(saved.get("conformance_report"), "conformance_report")
    config = ConformanceConfig.from_dict(_object(report.get("config"), "config"))
    if first_difference(config.to_dict(), report["config"]):
        raise ConformanceError("expected canonical matching configuration")
    actual = minimize_failing_trace(
        original, candidate_factory, config, max_runs=budget, control_factory=control_factory
    )
    # Local source filenames are not part of the identity. Counts, metadata,
    # both state hashes, the exact divergence and reduction costs are.
    _object(report.get("trace"), "trace")["name"] = None
    difference = first_difference(saved, actual.to_dict())
    receipt: dict = {
        "verified": difference is None,
        "mismatch_path": difference["path"] if difference else None,
        "candidate_runs": actual.runs,
        "control_runs": actual.control.runs if actual.control else 0,
        "reduced_trace_sha256": actual.report.trace_hash,
    }
    if audit_deletions and difference is None:
        receipt["deletion_audit"] = _deletion_audit(actual, candidate_factory, control_factory)
    return receipt
