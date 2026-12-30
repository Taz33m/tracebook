"""Compare two mirror revisions against the same reference trace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..conformance.model import first_difference
from .compare import BookReplayReport, run_book_replay
from .evidence import SavedBookReplay
from .minimize import same_book_replay_failure
from .model import ARTIFACT_SCHEMA_VERSION, BookReplayEvent, _positive_int
from .protocol import BookReplayAdapterFactory


@dataclass(frozen=True)
class BookReplayRevisionComparison:
    control: BookReplayReport
    candidate: BookReplayReport

    @property
    def verdict(self) -> str:
        if self.control.operational_failure or self.candidate.operational_failure:
            return "operational_failure"
        if self.control.conformant:
            return "both_conform" if self.candidate.conformant else "regression"
        if self.candidate.conformant:
            return "resolved"
        if (
            self.control.compared_events == self.candidate.compared_events
            and same_book_replay_failure(self.control, self.candidate)
        ):
            return "same_failure"
        return "different_failure"

    @property
    def exit_code(self) -> int:
        if self.verdict == "operational_failure":
            return 2
        return 0 if self.candidate.conformant else 1

    def to_dict(self) -> dict:
        return {
            "artifact_type": "tracebook.book-replay.comparison",
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "verdict": self.verdict,
            "control_report": self.control.to_dict(),
            "candidate_report": self.candidate.to_dict(),
        }


def compare_book_replay_revisions(
    events: Iterable[BookReplayEvent],
    control_factory: BookReplayAdapterFactory,
    candidate_factory: BookReplayAdapterFactory,
    *,
    trace_name: str | None = None,
    verify_snapshots: bool = False,
) -> BookReplayRevisionComparison:
    """Start independent sessions and retain both first-divergence reports."""
    trace = tuple(events)

    def compare(factory: BookReplayAdapterFactory) -> BookReplayReport:
        return run_book_replay(
            trace, factory, trace_name=trace_name, verify_snapshots=verify_snapshots
        )

    return BookReplayRevisionComparison(compare(control_factory), compare(candidate_factory))


def _recheck_once(
    saved: SavedBookReplay,
    candidate_factory: BookReplayAdapterFactory,
    *,
    control_factory: BookReplayAdapterFactory | None = None,
    require_same_engine: bool = False,
) -> dict:
    """Re-evaluate an archived failure against a new candidate revision."""
    result = run_book_replay(
        saved.events, candidate_factory, verify_snapshots=saved.report.verify_snapshots
    )
    control = None
    control_status = "recorded_only" if saved.control else "absent"
    if control_factory is not None:
        control = run_book_replay(
            saved.events, control_factory, verify_snapshots=saved.report.verify_snapshots
        )
        if control.operational_failure:
            control_status = "operational_failure"
        elif saved.control and saved.control.candidate_engine != control.candidate_engine:
            control_status = "identity_changed"
        else:
            control_status = "passed" if control.conformant else "diverged"
    same_engine = saved.report.candidate_engine == result.candidate_engine
    code = 2
    if result.operational_failure or control_status == "operational_failure":
        verdict = "operational_failure"
    elif control_status in {"diverged", "identity_changed"}:
        verdict = f"control_{control_status}"
    elif require_same_engine and not same_engine:
        verdict = "candidate_identity_changed"
    elif result.conformant:
        verdict = "resolved"
        code = 0
    elif result.compared_events == saved.report.compared_events and same_book_replay_failure(
        saved.report, result
    ):
        verdict = "reproduced"
        code = 1
    else:
        verdict = "changed_failure"
        code = 1
    return {
        "artifact_type": "tracebook.book-replay.recheck",
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "verdict": verdict,
        "exit_code": code,
        "same_candidate_engine": same_engine,
        "control_status": control_status,
        "saved_control_report": saved.control.to_dict() if saved.control else None,
        "current_control_report": control.to_dict() if control else None,
        "saved_report": saved.report.to_dict(),
        "current_report": result.to_dict(),
        "source_event_indexes": list(saved.source_indexes),
    }


def recheck_book_replay(
    saved: SavedBookReplay,
    candidate_factory: BookReplayAdapterFactory,
    *,
    control_factory: BookReplayAdapterFactory | None = None,
    require_same_engine: bool = False,
    repeat: int = 1,
) -> dict:
    """Use fresh sessions to check whether the new verdict repeats exactly."""
    repeat = _positive_int(repeat, "repeat")
    baseline: dict = {}
    for attempt in range(1, repeat + 1):
        current = _recheck_once(
            saved,
            candidate_factory,
            control_factory=control_factory,
            require_same_engine=require_same_engine,
        )
        if attempt == 1:
            baseline = current
        else:
            for field in ("current_report", "current_control_report"):
                difference = first_difference(baseline[field], current[field], f"$.{field}")
                if difference is not None:
                    return {
                        **baseline,
                        "exit_code": 2,
                        "verdict": "unstable",
                        "requested_runs": repeat,
                        "completed_runs": attempt,
                        "first_difference": difference,
                        "conflicting_run": {
                            "verdict": current["verdict"],
                            "current_report": current["current_report"],
                            "current_control_report": current["current_control_report"],
                        },
                    }
        if current["exit_code"] == 2:
            break
    return {**baseline, "requested_runs": repeat, "completed_runs": attempt}
