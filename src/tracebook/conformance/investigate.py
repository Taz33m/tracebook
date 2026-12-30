"""Produce a local, rechecked regression bundle for review in the replay viewer."""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

from ..events import MarketEvent
from ._publish import publication_parent, publish_directory
from .compare import ConformanceReport, ReplayStep, run_conformance
from .minimize import minimize_failing_trace
from .model import ConformanceConfig, ConformanceError, canonical_event_jsonl_line, first_difference
from .protocol import AdapterFactory
from .replay import render_window
from .replay_markdown import REPLAY_WINDOW, render_replay
from .verify_reduction import verify_reduction


def _json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _capture(
    root: Path,
    name: str,
    trace: Sequence[MarketEvent],
    factory: AdapterFactory,
    expected: ConformanceReport,
) -> None:
    steps: deque[ReplayStep] = deque(maxlen=REPLAY_WINDOW)
    report = run_conformance(trace, factory, expected.config, on_step=steps.append)
    drift = first_difference(expected.to_dict(), report.to_dict())
    if drift:
        raise ConformanceError(f"{name} replay changed at {drift['path']}")
    _json(root / f"{name}.json", render_window(report, steps))
    (root / f"{name}.md").write_text(render_replay(report, steps), encoding="utf-8")


def investigate(
    events: Sequence[MarketEvent],
    config: ConformanceConfig,
    candidate: AdapterFactory,
    control: AdapterFactory,
    destination: Path,
    max_runs: int,
) -> dict:
    """Check both sides twice and capture fresh replays before exposing the bundle."""
    destination = destination.expanduser()
    if destination.exists() or destination.is_symlink():
        raise ConformanceError("investigation output must be a new directory")
    original = tuple(events)
    result = minimize_failing_trace(original, candidate, config, max_runs, control_factory=control)
    if result.control is None:
        raise ConformanceError("a passing control is required")
    # Keep staging on the destination filesystem for a single directory rename.
    parent = destination.parent.resolve()
    destination = parent / destination.name
    with (
        publication_parent(parent) as parent_fd,
        TemporaryDirectory(dir=parent, prefix=".tracebook-") as temp,
    ):
        root = Path(temp)
        for filename, trace in (("original.jsonl", original), ("reduced.jsonl", result.events)):
            with (root / filename).open("wb") as output:
                for event in trace:
                    output.write(canonical_event_jsonl_line(event))
        proof = root / "proof.json"
        _json(proof, result.to_dict())
        receipt = verify_reduction(
            original,
            result.events,
            proof,
            candidate,
            control,
            max_runs,
            audit_deletions=len(result.events) <= max_runs,
        )
        if not receipt["verified"]:
            raise ConformanceError(f"reduction changed at {receipt['mismatch_path']}")
        _json(root / "verification.json", receipt)
        _capture(root, "candidate", result.events, candidate, result.report)
        _capture(root, "control", result.events, control, result.control.reduced)
        if not os.path.samestat(parent.stat(), os.fstat(parent_fd)):
            raise ConformanceError("investigation output parent changed")
        publish_directory(root, destination, parent_fd)
    return {
        "events": len(original),
        "reduced": len(result.events),
        "one_minimal": result.one_minimal,
        "control_vetoes": result.control.rejected,
        "verification": receipt,
    }
