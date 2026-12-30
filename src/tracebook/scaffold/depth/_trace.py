"""Reconstruct only the events actually attempted in the first failing run."""

from __future__ import annotations

import os
from pathlib import Path

from ...conformance.model import canonical_event_jsonl_line, trace_sha256
from ...recording._output import publish
from ._cases import Case


def prefix(case: Case, row: dict) -> dict:
    events = case.events()[: row["attempted"]]
    return {
        "name": case.name,
        "event_count": len(events),
        "event_index": row["first_failure"],
        "trace_sha256": trace_sha256(events),
    }


def destination(path: Path) -> Path:
    target = path.expanduser().absolute()
    if target.suffix.lower() not in (".jsonl", ".ndjson"):
        raise ValueError("--save-trace requires a .jsonl or .ndjson path")
    if os.path.lexists(target):
        raise ValueError(f"output already exists: {target}")
    if not target.parent.is_dir():
        raise ValueError(f"missing output directory: {target.parent}")
    return target


def save(target: Path, cases: tuple[Case, ...], first: dict) -> None:
    case = next(item for item in cases if item.name == first["name"])
    events = case.events()[: first["event_count"]]
    # Reuse the recording publisher's complete, exclusive file installation.
    publish((canonical_event_jsonl_line(event) for event in events), str(target))
    first["path"] = str(target)
