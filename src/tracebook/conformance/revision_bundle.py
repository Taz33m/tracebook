"""Self-contained local evidence from a revision comparison."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ._publish import publication_parent, publish_directory
from .model import ConformanceError, canonical_event_jsonl_line
from .replay import render_window
from .revision_reduce import Reduction
from .revisions import Comparison, RevisionReport


def _json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _captures(directory: Path, pair: Comparison) -> None:
    directory.mkdir()
    with (directory / "events.jsonl").open("wb") as handle:
        for event in pair.case.events:
            handle.write(canonical_event_jsonl_line(event))
    for role, run in (("baseline", pair.baseline), ("candidate", pair.candidate)):
        _json(directory / f"{role}.json", render_window(run.report, run.steps))


def new_output(destination: Path) -> Path:
    path = destination.expanduser().absolute()
    if path.exists() or path.is_symlink():
        raise ConformanceError(f"comparison output already exists: {path}")
    return path.parent.resolve() / path.name


def write_comparison(
    destination: Path,
    report: RevisionReport,
    data: dict,
    reductions: dict[str, Reduction] | None = None,
) -> None:
    """Publish complete outputs together. Source names never become path components."""
    destination = new_output(destination)
    parent = destination.parent
    with (
        publication_parent(parent) as fd,
        TemporaryDirectory(dir=parent, prefix=".tracebook-") as stage,
    ):
        root = Path(stage)
        for index, pair in enumerate(report.cases, 1):
            case_id = f"case-{index:04d}"
            _captures(root / case_id, pair)
            if reductions and case_id in reductions:
                _captures(root / case_id / "reduced", reductions[case_id].pair)
        _json(root / "comparison.json", data)
        if not os.path.samestat(parent.stat(), os.fstat(fd)):
            raise ConformanceError("comparison destination changed")
        publish_directory(root, destination, fd)
