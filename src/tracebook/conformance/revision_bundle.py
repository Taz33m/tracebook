"""Self-contained local evidence from a revision comparison."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from ._publish import publication_parent, publish_directory
from .model import ConformanceError, canonical_event_jsonl_line
from .replay import render_window
from .revision_reduce import Reduction
from .revision_summary import junit, markdown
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
        (root / "junit.xml").write_bytes(junit(report))
        (root / "README.md").write_text(markdown(report, data), encoding="utf-8")
        if not os.path.samestat(parent.stat(), os.fstat(fd)):
            raise ConformanceError("comparison destination changed")
        publish_directory(root, destination, fd)


def verification_root(path: Path) -> Path:
    root = path.expanduser().absolute()
    index = root / "comparison.json"
    if root.is_symlink() or not root.is_dir() or index.is_symlink() or not index.is_file():
        raise ConformanceError("verification requires a comparison directory with comparison.json")
    return root.resolve(strict=True)


def _check_directory(saved: Path, fresh: Path, relative: Path) -> None:
    """Walk only paths created by the fresh run. Include unexpected entries in the check."""
    expected = {entry.name for entry in fresh.iterdir()}
    found = {entry.name for entry in saved.iterdir()}
    if expected != found:
        name = min(expected ^ found)
        raise ConformanceError(f"comparison inventory differs at {str(relative/name)!r}")
    for name in sorted(expected):
        original = saved / name
        current = fresh / name
        info = original.lstat()
        label = str(relative / name)
        if current.is_dir():
            if not stat.S_ISDIR(info.st_mode):
                raise ConformanceError(f"expected comparison directory at {label!r}")
            _check_directory(original, current, relative / name)
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_size != current.stat().st_size:
            raise ConformanceError(f"comparison evidence differs at {label!r}")
        with original.open("rb") as left, current.open("rb") as right:
            while chunk := right.read(65536):
                if left.read(len(chunk)) != chunk:
                    raise ConformanceError(f"comparison evidence differs at {label!r}")
            if left.read(1):
                raise ConformanceError(f"comparison evidence differs at {label!r}")


def verify_comparison(
    directory: Path, report: RevisionReport, data: dict, reductions: dict[str, Reduction]
) -> None:
    """Rebuild all evidence from explicit adapters. Never take commands from a report."""
    with TemporaryDirectory() as isolated:
        fresh = Path(isolated) / "review"
        write_comparison(fresh, report, data, reductions)
        _check_directory(verification_root(directory), fresh, Path())
