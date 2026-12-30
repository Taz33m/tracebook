"""Audit a fresh Cargo build of the matcher trial against a captured run."""

from __future__ import annotations

import json
from pathlib import Path

from tracebook.conformance.model import ConformanceError


def _artifact(records: list[dict], package: str, crate: Path, source: str) -> dict:
    matches = [
        record
        for record in records
        if record.get("reason") == "compiler-artifact" and record["target"]["name"] == package
    ]
    if len(matches) != 1:
        raise ConformanceError(f"expected one compiled {package} target, found {len(matches)}")
    record = matches[0]
    if (
        record.get("fresh") is not False
        or Path(record["manifest_path"]) != crate / "Cargo.toml"
        or Path(record["target"]["src_path"]) != crate / source
        or record["package_id"].partition("#")[0] != "path+" + crate.as_uri()
    ):
        raise ConformanceError(f"Cargo did not freshly compile {package} from {crate}")
    return record


def checked_binary(run: Path, target: Path, cargo_output: str) -> Path:
    """Fail if a registry, Git cache or another run supplied the compiled engine."""
    records = [json.loads(line) for line in cargo_output.splitlines()]
    _artifact(records, "matcher", run / "candidate", "src/lib.rs")
    built = _artifact(records, "tracebook-adapter", run / "adapter", "src/main.rs")
    executable = built.get("executable")
    if not executable:
        raise ConformanceError("Cargo emitted no candidate executable")
    binary = Path(executable).resolve()
    if not binary.is_relative_to(target.resolve()) or not binary.is_file():
        raise ConformanceError("candidate executable is missing or outside this build")
    return binary
