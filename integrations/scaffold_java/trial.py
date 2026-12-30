"""Compile a generated Java adapter against a captured CoralME tree."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

from integrations.scaffold_java.coral import ENGINE, PINS
from tracebook.conformance import (
    ExternalProcessAdapterFactory,
    run_qualification,
    write_qualification_artifacts,
)
from tracebook.conformance.evidence import (
    candidate_snapshot_id,
    load_evidence_plan,
    prepare_evidence_workspace,
    write_evidence_manifest,
)
from tracebook.conformance.model import PinnedCandidateIdentity
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.java import render
from tracebook.scaffold.project import combine

IDENTITY = PinnedCandidateIdentity("CoralME (starter)", ENGINE.revision, ENGINE.snapshot)


def check_sources(run: Path) -> None:
    if candidate_snapshot_id(run / "candidate") != ENGINE.snapshot:
        raise ValueError("captured CoralME source changed")
    for pin in PINS[1:]:
        if candidate_snapshot_id(run / "build" / pin.folder) != pin.snapshot:
            raise ValueError(f"captured {pin.folder} source changed")


def compile_adapter(run: Path, checkouts: Path) -> Path:
    """Keep independent dependency copies in the workspace. No remote resolution."""
    root = run / "adapter"
    args = [sys.executable, "-B", "build.py"]
    dependencies = run / "build"
    dependencies.mkdir(exist_ok=True)
    for pin in PINS[1:]:
        copy = dependencies / pin.folder
        shutil.copytree(pin.verify(checkouts), copy)
        args.extend(["--sources", str(copy.resolve())])
    check_sources(run)

    files = combine(render(), fixtures(extended=True))
    files["Engine.java"] = Path(__file__).with_name("Engine.java").read_bytes()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)

    args.extend(
        [
            # The trial verified the checkout revision before staging this source-only copy.
            "--declared-revision",
            "--pin-sources",
            str((run / "candidate").resolve()),
            "com.coralblocks.coralme.OrderBook",
            ENGINE.revision,
            ENGINE.snapshot,
        ]
    )
    subprocess.run(args, cwd=root, timeout=120, check=True)  # nosec B603
    check_sources(run)
    return root


def factory(project: Path) -> ExternalProcessAdapterFactory:
    return ExternalProcessAdapterFactory(
        [sys.executable, "-B", "adapter.py"],
        cwd=project,
        expected_identity=IDENTITY,
        timeout_seconds=10,
    )


def qualify(run: Path, checkouts: Path, params: dict) -> str:
    project = compile_adapter(run, checkouts)
    before = candidate_snapshot_id(project)
    result = run_qualification(
        factory(project),
        profile=params["profile"],
        suite_version=params["suite_version"],
        seed=params["seed"],
        traces=params["traces"],
        events_per_trace=params["events_per_trace"],
        max_minimize_runs=params["max_minimize_runs"],
    )
    path = write_qualification_artifacts(result, run / "qualification")
    check_sources(run)
    if not result.qualified:
        raise ValueError(f"qualification failed, inspect {path}")
    if candidate_snapshot_id(project) != before:
        raise ValueError(f"{run.name} adapter changed during qualification")
    digest = hashlib.sha256((project / "adapter.jar").read_bytes()).hexdigest()
    print(f"{run.name}  {result.qualification_id}  JAR sha256:{digest}", flush=True)
    return before


def capture(checkouts: Path, workspace: Path) -> Path:
    path = prepare_evidence_workspace(
        ENGINE.verify(checkouts),
        workspace,
        candidate_name=IDENTITY.name,
        candidate_revision=IDENTITY.revision,
        expected_snapshot=IDENTITY.snapshot_id,
    )
    path, plan = load_evidence_plan(path)
    if plan["candidate"] != IDENTITY.to_dict():
        raise ValueError("evidence plan differs from the reviewed CoralME identity")
    runs = [path.parent / "runs" / row["run_id"] for row in plan["runs"]]
    builds = [qualify(run, checkouts, plan["qualification"]) for run in runs]
    for run in runs:
        check_sources(run)
        if candidate_snapshot_id(run / "adapter") != builds[0]:
            raise ValueError("the two runs must use identical adapters and compiled JARs")
    return write_evidence_manifest(
        path, expected_revision=ENGINE.revision, expected_plan_id=plan["plan_id"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkouts", type=Path, help="Directory containing coralme, coralds and coralpool"
    )
    parser.add_argument("workspace", type=Path, help="New evidence directory")
    args = parser.parse_args()
    try:
        manifest = capture(args.checkouts, args.workspace)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(f"Verified {manifest}")


if __name__ == "__main__":
    main()
