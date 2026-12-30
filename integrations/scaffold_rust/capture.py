"""Build the Rust starter twice against captured copies of the reviewed matcher pin."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess  # nosec B404
import tempfile
from pathlib import Path

from integrations.scaffold_rust.build import Build, compile_pinned, verify_receipt
from tracebook.conformance import (
    ExternalProcessAdapterFactory,
    run_qualification,
    write_qualification_artifacts,
)
from tracebook.conformance.evidence import (
    candidate_snapshot_id,
    load_evidence_plan,
    prepare_evidence_workspace,
    verify_evidence_manifest,
    write_evidence_manifest,
)
from tracebook.conformance.model import ConformanceError, PinnedCandidateIdentity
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


def checked_candidate(run: Path) -> str:
    observed = candidate_snapshot_id(run / "candidate")
    if observed != SNAPSHOT:
        raise ConformanceError(f"{run.name} source no longer matches the matcher pin")
    return observed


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


def qualify_run(run: Path, identity: PinnedCandidateIdentity, params: dict) -> Build:
    """Build using independently observed inputs. The host enforces the plan at every hello."""
    stage_adapter(run)
    build = compile_pinned(run, REVISION, checked_candidate(run))
    checked_candidate(run)
    factory = ExternalProcessAdapterFactory(
        [str(build.binary)], expected_identity=identity, timeout_seconds=10, cwd=run
    )
    result = run_qualification(
        factory,
        profile=params["profile"],
        suite_version=params["suite_version"],
        seed=params["seed"],
        traces=params["traces"],
        events_per_trace=params["events_per_trace"],
        max_minimize_runs=params["max_minimize_runs"],
    )
    write_qualification_artifacts(result, run / "qualification")
    checked_candidate(run)
    if not result.qualified:
        raise ConformanceError(f"{run.name} failed, see {run / 'qualification'}")
    build.verify()
    print(f"{run.name} qualified {result.qualification_id}", flush=True)
    return build


def trial(checkout: Path, workspace: Path) -> Path:
    path, plan = load_evidence_plan(prepare(checkout, workspace))
    identity = PinnedCandidateIdentity.from_dict(plan["candidate"])
    if identity != PinnedCandidateIdentity(ENGINE, REVISION, SNAPSHOT):
        raise ConformanceError("evidence plan no longer matches the reviewed matcher pin")
    builds = []
    for record in plan["runs"]:
        run = path.parent / "runs" / record["run_id"]
        builds.append(qualify_run(run, identity, plan["qualification"]))
    for build in builds:
        build.verify()
        if build.adapter_snapshot != builds[0].adapter_snapshot:
            raise ConformanceError("captured runs used different adapters or lockfiles")
    return write_evidence_manifest(
        path, expected_revision=REVISION, expected_plan_id=plan["plan_id"]
    )


def recheck(workspace: Path) -> Path:
    """Revalidate both qualification bundles and the separate local build receipts."""
    manifest_path = workspace.resolve() / "evidence-manifest.json"
    manifest = verify_evidence_manifest(manifest_path, expected_revision=REVISION)
    if manifest["candidate"] != PinnedCandidateIdentity(ENGINE, REVISION, SNAPSHOT).to_dict():
        raise ConformanceError("saved trial does not match the reviewed matcher pin")
    builds = [
        verify_receipt(manifest_path.parent / "runs" / record["run_id"], REVISION, SNAPSHOT)
        for record in manifest["runs"]
    ]
    if builds[0].adapter_snapshot != builds[1].adapter_snapshot:
        raise ConformanceError("saved runs used different adapters or lockfiles")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Recheck a retained trial without running candidates",
    )
    parser.add_argument(
        "checkout", nargs="?", type=Path, help="Local matcher Git checkout containing the pin"
    )
    parser.add_argument("workspace", type=Path, help="Evidence directory for both builds")
    args = parser.parse_args()
    if args.verify_only and args.checkout is not None:
        parser.error("--verify-only expects only the retained workspace")
    if not args.verify_only and args.checkout is None:
        parser.error("a new trial needs both a local matcher checkout and a new workspace")
    try:
        if args.verify_only:
            manifest = recheck(args.workspace)
        else:
            manifest = trial(args.checkout, args.workspace)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(f"Verified {manifest}")


if __name__ == "__main__":
    main()
