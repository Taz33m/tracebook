"""Compare two adapters against the same reference, stopping each at its first drift."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..events import MarketEvent
from .compare import ConformanceReport, ReplayStep, run_conformance
from .model import ConformanceConfig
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
    def status(self) -> str:
        before, after = self.baseline.report, self.candidate.report
        if before.operational_failure or after.operational_failure:
            return "unmeasured"
        if before.conformant:
            return "pass" if after.conformant else "regression"
        if after.conformant:
            return "fixed"
        if before.divergence != after.divergence:
            return "changed_failure"
        return "same_failure"

    def to_dict(self) -> dict:
        return {
            "name": self.case.name,
            "status": self.status,
            "baseline": self.baseline.report.to_dict(),
            "candidate": self.candidate.report.to_dict(),
        }


def compare_case(
    case: RevisionCase, baseline: AdapterFactory, candidate: AdapterFactory
) -> Comparison:
    """Run both sides to their own stopping points, including final snapshots and close."""
    return Comparison(case, Run.capture(case, baseline), Run.capture(case, candidate))
