"""Deterministically reduce an L3 book-replay divergence."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from numbers import Integral
from typing import Iterable, Optional, Tuple

from .compare import BookReplayReport, run_book_replay
from .model import (
    ARTIFACT_SCHEMA_VERSION,
    BookReplayConfig,
    BookReplayError,
    BookReplayEvent,
    EngineMetadata,
    trace_sha256,
)
from .protocol import BookReplayAdapterFactory


@dataclass(frozen=True)
class BookReplayMinimizationResult:
    """A reduced trace and the report proving it still diverges."""

    events: Tuple[BookReplayEvent, ...]
    original_event_count: int
    runs: int
    target_category: str
    one_minimal: bool
    budget_exhausted: bool
    report: BookReplayReport
    original_report: Optional[BookReplayReport] = None
    retained_event_indexes: Optional[Tuple[int, ...]] = None
    control_report: Optional[BookReplayReport] = None
    original_control_report: Optional[BookReplayReport] = None
    control_runs: int = 0

    def to_dict(self) -> dict:
        minimized_count = len(self.events)
        reduction_percent = (
            100.0 * (self.original_event_count - minimized_count) / self.original_event_count
            if self.original_event_count
            else 0.0
        )
        return {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "artifact_type": "tracebook.book-replay.minimization",
            **(
                {
                    "control_report": self.control_report.to_dict(),
                    "original_control_report": self.original_control_report.to_dict(),
                    "control_runs": self.control_runs,
                }
                if self.control_report and self.original_control_report
                else {}
            ),
            "original_event_count": self.original_event_count,
            "original_report": self.original_report.to_dict() if self.original_report else None,
            "retained_event_indexes": (
                list(self.retained_event_indexes)
                if self.retained_event_indexes is not None
                else None
            ),
            "minimized_event_count": minimized_count,
            "reduction_percent": reduction_percent,
            "runs": self.runs,
            "target_category": self.target_category,
            "one_minimal": self.one_minimal,
            "budget_exhausted": self.budget_exhausted,
            "minimized_trace_sha256": trace_sha256(self.events),
            "book_replay_report": self.report.to_dict(),
        }


def _reject_operational_failure(
    report: BookReplayReport,
    target_category: str,
    run_number: int,
) -> None:
    divergence = report.divergence
    if target_category != "protocol" and divergence is not None and report.operational_failure:
        kind = "adapter_close_error" if divergence.close_error is not None else divergence.kind
        message = divergence.close_error or divergence.message
        raise BookReplayError(
            "candidate protocol failure during semantic minimization "
            f"run {run_number}: {kind}: {message}"
        )


def same_book_replay_failure(original: BookReplayReport, trial: BookReplayReport) -> bool:
    """Match the operation, field and observed values that caused the failure."""
    first, second = original.divergence, trial.divergence
    if first is None or second is None:
        return False
    if original.operational_failure or trial.operational_failure:
        return (
            original.operational_failure == trial.operational_failure
            and first.category == second.category
            and first.kind == second.kind
            and first.path == second.path
            and first.message == second.message
            and (first.kind == "adapter_close_error" or first.event == second.event)
            and first.reference == second.reference
            and first.candidate == second.candidate
            and first.close_error == second.close_error
            and first.snapshot_error == second.snapshot_error
        )
    return (
        first.category == second.category
        and first.kind == second.kind
        and first.event == second.event
        and first.path == second.path
        and first.reference == second.reference
        and first.candidate == second.candidate
    )


def minimize_book_replay_failure(
    events: Iterable[BookReplayEvent],
    candidate_factory: BookReplayAdapterFactory,
    config: Optional[BookReplayConfig] = None,
    max_runs: int = 100,
    trace_name: Optional[str] = None,
    expected_candidate_engine: Optional[EngineMetadata] = None,
    *,
    expected_failure: Optional[BookReplayReport] = None,
    control_factory: Optional[BookReplayAdapterFactory] = None,
    expected_control_engine: Optional[EngineMetadata] = None,
    verify_snapshots: bool = False,
) -> BookReplayMinimizationResult:
    """Delta-debug a failure while preserving its first-divergence category."""
    if isinstance(max_runs, bool) or not isinstance(max_runs, Integral) or max_runs <= 0:
        raise BookReplayError("max_runs must be a positive integer")
    max_runs = int(max_runs)
    config = config or BookReplayConfig()
    original = tuple(events)
    compare = partial(
        run_book_replay,
        candidate_factory=candidate_factory,
        config=config,
        verify_snapshots=verify_snapshots,
    )
    initial = compare(original, trace_name=trace_name)
    runs = 1
    if initial.conformant or initial.divergence is None:
        raise BookReplayError("trace is conformant and cannot be minimized")
    candidate_engine = expected_candidate_engine or initial.candidate_engine
    if initial.candidate_engine != candidate_engine:
        raise BookReplayError("candidate engine metadata changed during minimization")

    if expected_failure is not None and (
        initial.compared_events != expected_failure.compared_events
        or not same_book_replay_failure(expected_failure, initial)
    ):
        raise BookReplayError("campaign minimization changed the original divergence on replay")

    target = initial.divergence.category
    _reject_operational_failure(initial, target, runs)
    prefix_length = initial.divergence.event_index
    current = original[:prefix_length] if prefix_length > 0 else original
    control_runs = 0
    original_control: Optional[BookReplayReport] = None
    current_control: Optional[BookReplayReport] = None

    def check_control(trace: Tuple[BookReplayEvent, ...]) -> BookReplayReport:
        nonlocal control_runs
        if control_factory is None:
            raise BookReplayError("missing control factory")
        control_runs += 1
        result = run_book_replay(
            trace,
            control_factory,
            config,
            verify_snapshots=verify_snapshots,
            trace_name=trace_name if trace == original else None,
        )
        pinned = original_control.candidate_engine if original_control else expected_control_engine
        if pinned is not None and result.candidate_engine != pinned:
            raise BookReplayError("control engine metadata changed during minimization")
        if result.operational_failure:
            raise BookReplayError(f"control protocol failure during reduction run {control_runs}")
        return result

    if control_factory is not None:
        if initial.operational_failure:
            raise BookReplayError("paired minimization requires a semantic divergence")
        original_control = check_control(original)
        if not original_control.conformant:
            raise BookReplayError("control diverged on original trace")
        current_control = check_control(current) if current != original else original_control
        if not current_control.conformant:
            raise BookReplayError("control diverged on compared prefix")

    current_report = (
        replace(
            initial,
            trace_name=None,
            trace_hash=trace_sha256(current),
            event_count=len(current),
        )
        if current != original
        else initial
    )
    # Deletions act on positions. Reconstructing them by value would conflate
    # repeated identical events that occupied different slots in the input.
    retained = tuple(range(1, len(current) + 1))
    granularity = 2
    one_minimal = len(current) == 0

    while len(current) >= 2 and runs < max_runs:
        chunk_size = int(math.ceil(len(current) / granularity))
        reduced = False
        completed_round = True
        for start in range(0, len(current), chunk_size):
            if runs >= max_runs:
                completed_round = False
                break
            trial = current[:start] + current[start + chunk_size :]
            if not trial:
                continue
            report = compare(trial)
            runs += 1
            if report.candidate_engine != candidate_engine:
                raise BookReplayError("candidate engine metadata changed during minimization")
            _reject_operational_failure(report, target, runs)
            if same_book_replay_failure(initial, report) and (
                initial.operational_failure
                or (start + chunk_size < len(current) and report.compared_events == len(trial))
            ):
                if control_factory is not None:
                    trial_control = check_control(trial)
                    if not trial_control.conformant:
                        continue
                    current_control = trial_control
                retained = retained[:start] + retained[start + chunk_size :]
                current = trial
                current_report = report
                granularity = max(2, granularity - 1)
                reduced = True
                break
        if reduced:
            one_minimal = len(current) == 0
            continue
        if not completed_round:
            break
        if granularity >= len(current):
            one_minimal = True
            break
        granularity = min(len(current), granularity * 2)

    if len(current) == 1 and not one_minimal and runs < max_runs:
        empty_report = compare(())
        runs += 1
        if empty_report.candidate_engine != candidate_engine:
            raise BookReplayError("candidate engine metadata changed during minimization")
        _reject_operational_failure(empty_report, target, runs)
        if same_book_replay_failure(initial, empty_report):
            retained = ()
            current = ()
            current_report = empty_report
        one_minimal = True

    return BookReplayMinimizationResult(
        events=current,
        original_event_count=len(original),
        runs=runs,
        target_category=target,
        one_minimal=one_minimal,
        budget_exhausted=runs >= max_runs and not one_minimal,
        report=current_report,
        original_report=initial,
        retained_event_indexes=retained,
        control_report=current_control,
        original_control_report=original_control,
        control_runs=control_runs,
    )


__all__ = ["BookReplayMinimizationResult", "minimize_book_replay_failure"]
