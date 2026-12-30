"""Compile a generated Java adapter against a captured CoralME tree."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

from integrations.scaffold_java.coral import ENGINE, PINS
from tracebook.conformance import ExternalProcessAdapterFactory
from tracebook.conformance.evidence import candidate_snapshot_id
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
    for pin in PINS[1:]:
        copy = run / "build" / pin.folder
        shutil.copytree(pin.verify(checkouts), copy)
        args.extend(["--sources", str(copy.resolve())])
    check_sources(run)

    files = combine(render(), fixtures())
    files["Engine.java"] = Path(__file__).with_name("Engine.java").read_bytes()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)

    args.extend(
        [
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
