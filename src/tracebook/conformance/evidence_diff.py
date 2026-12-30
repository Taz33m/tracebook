"""Read-only comparison of independently pinned qualification workspaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .evidence import (
    MANIFEST_FILENAME,
    PLAN_FILENAME,
    _check_saved_manifest,
    _required_text,
    _sha256_id,
    _verify_loaded_plan,
    load_evidence_plan,
)
from .model import ConformanceError


@dataclass(frozen=True)
class Capture:
    root: Path
    plan: dict
    manifest: dict
    qualification: dict
    saved: bool
    inventory: dict


def load_capture(
    path: str | Path,
    *,
    revision: str,
    snapshot: str | None = None,
    manifest_id: str | None = None,
) -> Capture:
    """Accept a workspace, its plan, or the exact saved manifest to recheck."""
    source = Path(path).expanduser()
    if source.is_symlink():
        raise ConformanceError(f"evidence input must not be a symbolic link: {source}")
    directory = source.is_dir()
    root = source if directory else source.parent
    plan_path, plan = load_evidence_plan(root / PLAN_FILENAME)
    if revision != _required_text(revision, "revision"):
        raise ConformanceError("revision must not contain surrounding whitespace")
    if (
        snapshot is not None
        and _sha256_id(snapshot, "snapshot") != plan["candidate"]["snapshot_id"]
    ):
        raise ConformanceError("candidate snapshot differs from requested snapshot")
    inventory: dict = {}
    verified = _verify_loaded_plan(plan_path, plan, revision, inventory=inventory)
    manifest = verified.manifest
    if (
        manifest_id is not None
        and _sha256_id(manifest_id, "manifest ID") != manifest["manifest_id"]
    ):
        raise ConformanceError("fresh manifest differs from requested manifest ID")
    explicit = not directory and source.name != PLAN_FILENAME
    saved = source if explicit else root / MANIFEST_FILENAME
    check_saved = explicit or saved.exists() or saved.is_symlink()
    if check_saved:
        _check_saved_manifest(saved, manifest)
    return Capture(plan_path.parent, plan, manifest, verified.qualification, check_saved, inventory)


def source_changes(baseline: Capture, candidate: Capture) -> list[dict]:
    """Show only changed relative names, content hashes, lengths and executable modes."""
    before, after = baseline.inventory, candidate.inventory
    return [
        {
            "path": path,
            "change": (
                "added" if path not in before else "removed" if path not in after else "modified"
            ),
            "baseline": before.get(path),
            "candidate": after.get(path),
        }
        for path in sorted(before.keys() | after.keys())
        if before.get(path) != after.get(path)
    ]
