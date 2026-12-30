"""Audit a fresh Cargo build of the matcher trial against a captured run."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess  # nosec B404
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tracebook.conformance.evidence import candidate_snapshot_id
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


_DEPENDENCIES = (
    "candidate/src/lib.rs",
    "candidate/src/book/matching.rs",
    "candidate/src/book/snapshot.rs",
    "adapter/src/engine.rs",
    "adapter/src/main.rs",
)


def check_inputs(run: Path, binary: Path) -> None:
    """Confirm the binary's own dependency list reaches the captured matching code."""
    dependencies = binary.with_suffix(".d").read_bytes().splitlines()
    line = dependencies[0] + b" " if dependencies else b""
    for name in _DEPENDENCIES:
        escaped = os.fsencode(run / name).replace(b" ", b"\\ ")
        if b" " + escaped + b" " not in line:
            raise ConformanceError(f"compiled binary dependency list is missing {name}")


def file_digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ConformanceError(f"expected regular build input {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class Build:
    binary: Path
    binary_digest: str
    adapter_snapshot: str

    def verify(self) -> None:
        run = self.binary.parents[1]
        if not os.access(self.binary, os.X_OK):
            raise ConformanceError(f"{run.name} retained binary is not executable")
        if self.binary.is_symlink() or file_digest(self.binary) != self.binary_digest:
            raise ConformanceError(f"{run.name} binary changed after compilation")
        if candidate_snapshot_id(run / "adapter") != self.adapter_snapshot:
            raise ConformanceError(f"{run.name} adapter changed during the trial")

    def receipt(self, revision: str, snapshot: str) -> bytes:
        adapter = self.binary.parents[1] / "adapter"
        fields = {
            "revision": revision,
            "snapshot_id": snapshot,
            "checked_dependencies": _DEPENDENCIES,
            "binary_sha256": self.binary_digest,
            "adapter_snapshot": self.adapter_snapshot,
            "translation_sha256": file_digest(adapter / "src/engine.rs"),
            "lock_sha256": file_digest(adapter / "Cargo.lock"),
        }
        return (json.dumps(fields, indent=2, sort_keys=True) + "\n").encode("utf-8")


def verify_receipt(run: Path, revision: str, snapshot: str) -> Build:
    """Check what remains on disk against the local receipt without starting a binary."""
    binary = run / "build/tracebook-adapter"
    build = Build(binary, file_digest(binary), candidate_snapshot_id(run / "adapter"))
    receipt = run / "build/compile-inputs.json"
    if (
        receipt.is_symlink()
        or not receipt.is_file()
        or receipt.read_bytes() != build.receipt(revision, snapshot)
    ):
        raise ConformanceError(f"{run.name} build no longer matches its compile-inputs.json")
    build.verify()
    return build


def compile_pinned(run: Path, revision: str, snapshot: str) -> Build:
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
        adapter_snapshot = candidate_snapshot_id(adapter)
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
        check_inputs(run, binary)
        output = run / "build/tracebook-adapter"
        with binary.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        output.chmod(0o755)
        build = Build(output, file_digest(binary), adapter_snapshot)
        build.verify()
        # This local build receipt is separate from Tracebook's verified bundle.
        with (run / "build/compile-inputs.json").open("xb") as handle:
            handle.write(build.receipt(revision, snapshot))
    return build
