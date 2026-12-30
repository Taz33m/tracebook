"""Compare two adapters against the same reference, stopping each at its first drift."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..events import MarketEvent
from .compare import ConformanceReport, ReplayStep, run_conformance
from .model import ConformanceConfig, first_difference
from .protocol import AdapterFactory
from .replay_markdown import REPLAY_WINDOW


@dataclass(frozen=True)
class RevisionCase:
    name: str
    events: tuple[MarketEvent, ...]
    config: ConformanceConfig = ConformanceConfig()


@dataclass(frozen=True)
class Run:
    report: ConformanceReport
    steps: tuple[ReplayStep, ...]

    def symptom(self) -> dict:
        """Compare the first difference and the observation containing it."""
        diff = self.report.divergence
        observation = self.steps[-1].candidate if self.steps else None
        data = observation.to_dict() if observation is not None else None
        if data is not None:
            # Diagnostic prose is outside protocol conformance.
            del data["outcome"]["message"]
        return {
            "divergence": diff.to_dict() if diff else None,
            "observation": data,
            "stage": "final" if self.report.final_state_hash is not None else "event",
        }

    @classmethod
    def capture(cls, case: RevisionCase, factory: AdapterFactory) -> Run:
        window: deque[ReplayStep] = deque(maxlen=REPLAY_WINDOW)
        report = run_conformance(case.events, factory, case.config, on_step=window.append)
        return cls(report, tuple(window))


@dataclass(frozen=True)
class Comparison:
    case: RevisionCase
    baseline: Run
    candidate: Run

    @property
    def failure_change(self) -> dict | None:
        if any(
            r.report.conformant or r.report.operational_failure
            for r in (self.baseline, self.candidate)
        ):
            return None
        change = first_difference(self.baseline.symptom(), self.candidate.symptom())
        if change:
            change["baseline"] = change.pop("reference")
        return change

    @property
    def status(self) -> str:
        before, after = self.baseline.report, self.candidate.report
        if before.operational_failure or after.operational_failure:
            return "unmeasured"
        if before.conformant:
            return "pass" if after.conformant else "regression"
        if after.conformant:
            return "fixed"
        if self.failure_change is not None:
            return "changed_failure"
        return "same_failure"

    def to_dict(self) -> dict:
        return {
            "name": self.case.name,
            "status": self.status,
            "failure_change": self.failure_change,
            "baseline": self.baseline.report.to_dict(),
            "candidate": self.candidate.report.to_dict(),
        }


def compare_case(
    case: RevisionCase, baseline: AdapterFactory, candidate: AdapterFactory
) -> Comparison:
    """Run both sides to their own stopping points, including final snapshots and close."""
    return Comparison(case, Run.capture(case, baseline), Run.capture(case, candidate))
