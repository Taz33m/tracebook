"""Build the C++ starter against a reviewed local Liquibook checkout."""

from __future__ import annotations

import argparse
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

from tracebook.conformance import (
    ExternalProcessAdapterFactory,
    run_qualification,
    write_qualification_artifacts,
)
from tracebook.conformance.evidence import candidate_snapshot_id
from tracebook.conformance.exit_codes import exit_code_for_artifact
from tracebook.conformance.model import PinnedCandidateIdentity
from tracebook.scaffold import doctor
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.cpp import render
from tracebook.scaffold.project import combine, publish

REVISION = "c2bc8e6541e49c598a66f4b24fb740e8193816b8"
SNAPSHOT = "sha256:6d18d9c2b57f96673c2c3e54483a6fb183d02f0a39a6d15a7f72d4b6794507ba"
IDENTITY = PinnedCandidateIdentity("Liquibook (public replace)", REVISION, SNAPSHOT)


def verify(checkout: Path) -> Path:
    """Check both the declared commit and the actual include tree."""
    git = shutil.which("git")
    if git is None:
        raise ValueError("verifying the local Liquibook revision requires Git")
    head = subprocess.check_output(  # nosec B603
        [git, "--no-replace-objects", "rev-parse", "--verify", "HEAD"],
        cwd=checkout,
        text=True,
        timeout=15,
    )
    if head.strip() != REVISION:
        raise ValueError(f"expected Liquibook revision {REVISION}")
    include = checkout.resolve() / "src"
    if candidate_snapshot_id(include) != SNAPSHOT:
        raise ValueError("the local src tree differs from the reviewed Liquibook snapshot")
    return include


def compile_trial(checkout: Path, destination: Path) -> Path:
    include = verify(checkout)
    files = combine(render(), fixtures(extended=True))
    files["engine.hpp"] = Path(__file__).with_name("liquibook.hpp").read_bytes()
    root = publish(destination, files)
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "build.py",
            "--pin-headers",
            include,
            "book/order_book.h",
            REVISION,
            SNAPSHOT,
        ],
        cwd=root,
        timeout=180,
        check=True,
    )
    verify(checkout)
    return root


def factory(root: Path) -> ExternalProcessAdapterFactory:
    return ExternalProcessAdapterFactory(
        [sys.executable, str(root / "adapter.py")],
        cwd=root,
        expected_identity=IDENTITY,
        timeout_seconds=10,
    )


def summarize(payload: dict, path: Path) -> int:
    code = exit_code_for_artifact(payload)
    label = ("PASS", "DIFFERENT", "ERROR")[code]
    print(f"{label}  {path}")
    if failure := payload["campaign"].get("failure"):
        print(
            f"{failure['failure_class']} at event {failure['original_divergence_event']}. "
            f"Replay {failure['minimized_event_count']} events from {path.parent / 'reduced.jsonl'}"
        )
    return code


def run(checkout: Path, destination: Path) -> int:
    root = compile_trial(checkout, destination)
    candidate = factory(root)
    report = doctor.diagnose(root, candidate)
    print(doctor.render(report), flush=True)
    if report["errors"]:
        return 2
    result = run_qualification(
        candidate, "fifo-limit-v1", suite_version="v2", seed=42, traces=25, events_per_trace=200
    )
    verify(checkout)
    path = write_qualification_artifacts(result, root / "qualification")
    qualification_code = summarize(result.to_dict(), path)
    return qualification_code or int(report["passed"] != len(report["checks"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Local Git checkout at the reviewed revision")
    parser.add_argument("destination", type=Path, help="New directory for adapter and evidence")
    args = parser.parse_args()
    try:
        return run(args.checkout, args.destination)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
