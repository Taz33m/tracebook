"""Shrink a change even when neither build passes the original trace."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .model import ConformanceError, first_difference
from .protocol import AdapterFactory
from .revisions import Comparison, Run, compare_case


@dataclass(frozen=True)
class Reduction:
    retained: tuple[int, ...]
    pair: Comparison
    trials: int
    one_minimal: bool

    def to_dict(self) -> dict:
        return dict(
            retained_positions=list(self.retained),
            trials=self.trials,
            one_minimal=self.one_minimal,
            verified=True,
            comparison=self.pair.to_dict(),
        )


def _signature(run: Run, positions: tuple[int, ...]) -> dict | None:
    """Preserve which original action triggered each symptom, even after renumbering."""
    diff = run.report.divergence
    if diff is None:
        return None
    terminal = run.report.final_state_hash is not None
    return dict(
        trigger=None if terminal else positions[diff.event_index - 1],
        category=diff.category,
        kind=diff.kind,
        path=diff.path,
        reference=diff.reference,
        candidate=diff.candidate,
    )


def _predicate(pair: Comparison, positions: tuple[int, ...]) -> dict:
    change = pair.failure_change
    return dict(
        status=pair.status,
        baseline=_signature(pair.baseline, positions),
        candidate=_signature(pair.candidate, positions),
        changed_field=change["path"] if change else None,
    )


def reduce_comparison(
    original: Comparison, baseline: AdapterFactory, candidate: AdapterFactory, max_trials: int
) -> Reduction:
    """Try chunk deletions, then individual events. Always recheck the final pair."""
    if type(max_trials) is not int or max_trials <= 0:
        raise ConformanceError("max_trials must be a positive integer")
    if original.status not in ("fixed", "regression", "changed_failure"):
        raise ConformanceError("reduction requires an observed change")
    case = original.case
    positions = tuple(range(1, len(case.events) + 1))
    predicate = _predicate(original, positions)
    triggers = {s["trigger"] for s in (predicate["baseline"], predicate["candidate"]) if s}

    def replay(keep: tuple[int, ...]) -> Comparison:
        inputs = replace(case, events=tuple(case.events[i - 1] for i in keep))
        pair = compare_case(inputs, baseline, candidate)
        if pair.status == "unmeasured":
            raise ConformanceError(f"{case.name!r} adapter failed during comparison reduction")
        for role, before, after in (
            ("baseline", original.baseline, pair.baseline),
            ("candidate", original.candidate, pair.candidate),
        ):
            if before.report.candidate_engine != after.report.candidate_engine:
                raise ConformanceError(f"{role} metadata changed during comparison reduction")
        return pair

    selected = original
    trials = 0
    width = max(1, len(positions) // 2)
    complete = False
    while True:
        for start in range(0, len(positions), width):
            if not triggers.isdisjoint(positions[start : start + width]):
                continue
            if trials == max_trials:
                break
            keep = positions[:start] + positions[start + width :]
            observed = replay(keep)
            trials += 1
            if first_difference(predicate, _predicate(observed, keep)) is None:
                selected, positions = observed, keep
                break
        else:
            if width == 1:
                complete = True
                break
            width = max(1, width // 2)
            continue
        if trials == max_trials:
            break
        # A deletion changes the book for later events. Restart at the
        # beginning so that a rejected earlier deletion is reconsidered.
        width = min(width, max(1, len(positions) // 2))

    verified = replay(positions)
    for side, saved, fresh in (
        ("baseline", selected.baseline, verified.baseline),
        ("candidate", selected.candidate, verified.candidate),
    ):
        if saved.report != fresh.report or first_difference(saved.symptom(), fresh.symptom()):
            raise ConformanceError(f"{side} changed during reduction verification")
    return Reduction(positions, verified, trials, complete)
