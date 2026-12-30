"""Build the Rust starter twice against captured copies of the reviewed matcher pin."""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
import tempfile
from pathlib import Path

from tracebook.conformance.evidence import candidate_snapshot_id, prepare_evidence_workspace
from tracebook.conformance.model import ConformanceError
from tracebook.scaffold.rust import render

ENGINE = "gocronx/matcher (scaffold trial)"
REVISION = "b8d48356c8a2677e0d8a1965d754e3c4884bb947"
SNAPSHOT = "sha256:1055904eb895d9768f9084907701e3569917126fcbe4d1fe96be3544e507b645"


def _git(checkout: Path, *args: str) -> bytes:
    git = shutil.which("git")
    if not git:
        raise ConformanceError("exporting the matcher pin requires Git")
    return subprocess.run(  # nosec B603
        [git, "--no-replace-objects", "-c", "protocol.allow=never", *args],
        cwd=checkout,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        check=True,
        stdout=subprocess.PIPE,
        timeout=60,
    ).stdout


def export_pin(checkout: Path, root: Path) -> None:
    """Export the pinned Git blobs, excluding Cargo markers and working-tree edits."""
    entries = _git(checkout, "ls-tree", "-rz", "--full-tree", REVISION)
    for entry in entries.rstrip(b"\0").split(b"\0"):
        record, filename = entry.split(b"\t", 1)
        mode, kind, oid = record.decode("ascii").split()
        path = Path(filename.decode("utf-8"))
        if (
            kind != "blob"
            or mode not in {"100644", "100755"}
            or path.is_absolute()
            or ".." in path.parts
            or ".git" in path.parts
        ):
            raise ConformanceError(f"unexpected matcher tree entry {entry!r}")
        output = root / path
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(_git(checkout, "cat-file", "blob", oid))
        output.chmod(0o755 if mode == "100755" else 0o644)


def prepare(checkout: Path, workspace: Path) -> Path:
    with tempfile.TemporaryDirectory(prefix="matcher-export-") as scratch:
        export_pin(checkout, Path(scratch))
        return prepare_evidence_workspace(
            scratch,
            workspace,
            candidate_name=ENGINE,
            candidate_revision=REVISION,
            expected_snapshot=SNAPSHOT,
        )


def checked_candidate(run: Path) -> Path:
    candidate = run / "candidate"
    if candidate_snapshot_id(candidate) != SNAPSHOT:
        raise ConformanceError(f"{run.name} source no longer matches the matcher pin")
    return candidate


def stage_adapter(run: Path) -> None:
    """Keep the generator's server and only substitute the translation and dependency."""
    checked_candidate(run)
    files = render()
    source = Path(__file__).resolve().parent
    files["src/engine.rs"] = (source / "engine.rs").read_bytes()
    files["Cargo.lock"] = (source.parent / "gocronx_matcher/Cargo.lock").read_bytes()
    files["Cargo.toml"] = files["Cargo.toml"].replace(
        b"[dependencies]", b'[dependencies]\nmatcher = { path = "../candidate" }'
    )
    for relative, content in files.items():
        path = run / "adapter" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(content)
