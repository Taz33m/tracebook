"""Rebuild a paired minimization receipt from explicit, caller-selected adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..events import MarketEvent
from .minimize import DEFAULT_MINIMIZE_RUNS, minimize_failing_trace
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


def verify_reduction(
    original: Sequence[MarketEvent],
    reduced: Sequence[MarketEvent],
    report_path: Path,
    candidate_factory: AdapterFactory,
    control_factory: AdapterFactory,
    max_runs: int = DEFAULT_MINIMIZE_RUNS,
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
    return {
        "verified": difference is None,
        "mismatch_path": difference["path"] if difference else None,
        "candidate_runs": actual.runs,
        "control_runs": actual.control.runs if actual.control else 0,
        "reduced_trace_sha256": actual.report.trace_hash,
    }
