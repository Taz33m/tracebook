"""Audit a fresh Cargo build of the matcher trial against a captured run."""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404
import tempfile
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


def compile_pinned(run: Path, revision: str, snapshot: str) -> Path:
    """Compile offline, retain the verified executable, discard this run's target cache."""
    cargo = shutil.which("cargo")
    if cargo is None:
        raise ConformanceError("the matcher trial requires Cargo and Rust 1.88 or later")
    run = run.resolve()
    adapter = run / "adapter"
    with tempfile.TemporaryDirectory(prefix="cargo-", dir=run / "cache") as scratch:
        env = {
            **os.environ,
            "TRACEBOOK_CANDIDATE_REVISION": revision,
            "TRACEBOOK_CANDIDATE_SNAPSHOT": snapshot,
            "CARGO_TARGET_DIR": scratch,
            "CARGO_INCREMENTAL": "0",
            "CARGO_PROFILE_DEV_DEBUG": "0",
            "RUSTC_WRAPPER": "",
            "RUSTC_WORKSPACE_WRAPPER": "",
        }
        # Cargo updates the integration lock for the path dependency first.
        subprocess.run(  # nosec B603
            [cargo, "tree", "--offline", "--depth=1"],
            cwd=adapter,
            env=env,
            check=True,
            timeout=90,
        )
        result = subprocess.run(  # nosec B603
            [cargo, "build", "--offline", "--locked", "--message-format=json-render-diagnostics"],
            cwd=adapter,
            env=env,
            check=True,
            timeout=300,
            text=True,
            stdout=subprocess.PIPE,
        )
        binary = checked_binary(run, Path(scratch), result.stdout)
        output = run / "build/tracebook-adapter"
        with binary.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        output.chmod(0o755)
    return output
