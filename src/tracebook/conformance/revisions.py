"""Compare two adapters against the same reference, stopping each at its first drift."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass

from ..events import MarketEvent
from .compare import ConformanceReport, ReplayStep, run_conformance
from .model import ConformanceConfig, ConformanceError, EngineMetadata, first_difference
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


@dataclass(frozen=True)
class RevisionReport:
    cases: tuple[Comparison, ...]
    strict: bool = False
    repeat: int = 1

    @property
    def exit_code(self) -> int:
        statuses = {pair.status for pair in self.cases}
        if "unmeasured" in statuses:
            return 2
        failures = {"regression", "changed_failure"}
        if self.strict:
            failures.add("same_failure")
        return int(bool(failures & statuses))

    def to_dict(self) -> dict:
        counts = Counter(pair.status for pair in self.cases)
        return {
            "artifact_type": "tracebook.conformance.revision-comparison",
            "schema_version": 1,
            "strict": self.strict,
            "runs_per_side": self.repeat,
            "exit_code": self.exit_code,
            "case_count": len(self.cases),
            "counts": {
                s: counts[s]
                for s in (
                    "pass",
                    "regression",
                    "fixed",
                    "same_failure",
                    "changed_failure",
                    "unmeasured",
                )
            },
            "cases": [
                dict(pair.to_dict(), case_id=f"case-{i:04d}")
                for i, pair in enumerate(self.cases, 1)
            ],
        }


def compare_revisions(
    cases: Iterable[RevisionCase],
    baseline: AdapterFactory,
    candidate: AdapterFactory,
    *,
    strict: bool = False,
    repeat: int = 1,
    baseline_version: str | None = None,
    candidate_version: str | None = None,
) -> RevisionReport:
    """Load inputs once. Neither peer can affect which traces the other receives."""
    if type(repeat) is not int or repeat < 1:
        raise ConformanceError("repeat must be a positive integer")
    for version in (baseline_version, candidate_version):
        if version is not None and (not isinstance(version, str) or not version.strip()):
            raise ConformanceError("expected nonempty adapter version")
    workload = tuple(cases)
    if not workload:
        raise ConformanceError("comparison requires at least one case")
    names = set()
    for case in workload:
        if not isinstance(case.name, str) or not case.name.strip() or case.name in names:
            raise ConformanceError("comparison requires distinct nonempty case names")
        names.add(case.name)
        if not isinstance(case.events, tuple) or not all(
            isinstance(e, MarketEvent) for e in case.events
        ):
            raise ConformanceError("expected a tuple of MarketEvent inputs")
        if not isinstance(case.config, ConformanceConfig):
            raise ConformanceError("expected a matching configuration")
    engines: dict[str, EngineMetadata] = {}
    results = []
    for case in workload:
        pair = compare_case(case, baseline, candidate)
        for side, run in (("baseline", pair.baseline), ("candidate", pair.candidate)):
            identity = run.report.candidate_engine
            pin = baseline_version if side == "baseline" else candidate_version
            if pin is not None and identity.version != pin:
                raise ConformanceError(
                    f"{side} expected version {pin!r}, observed {identity.version!r}"
                )
            if engines.setdefault(side, identity) != identity:
                raise ConformanceError(f"{side} engine metadata changed at {case.name!r}")
        for iteration in range(2, repeat + 1):
            repeated = compare_case(case, baseline, candidate)
            for label, first, again in (
                ("baseline", pair.baseline, repeated.baseline),
                ("candidate", pair.candidate, repeated.candidate),
            ):
                change = first_difference(first.report.to_dict(), again.report.to_dict())
                if not change:
                    change = first_difference(first.symptom(), again.symptom())
                if change:
                    raise ConformanceError(
                        f"{case.name!r} {label} changed on run {iteration} at {change['path']}"
                    )
        results.append(pair)
    return RevisionReport(tuple(results), strict, repeat)
