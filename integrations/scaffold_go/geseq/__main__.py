"""Measure the pinned starter. Optionally compare the archived 865-line adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess  # nosec B404
import sys
from tempfile import TemporaryDirectory

from tracebook import __version__

from . import build, study


def evaluate(candidate: build.Candidate) -> dict:
    report = study.starter_checks(candidate)
    report["profiles"] = {
        profile: study.qualification(candidate, profile) for profile in study.PROFILES
    }
    report["boundaries"] = study.boundaries(candidate)
    return report


def run(root: Path, *, with_draft: bool) -> dict:
    modern = evaluate(build.starter(root / "starter"))
    result = dict(
        artifact_type="tracebook.geseq.trial",
        schema_version=1,
        tracebook=__version__,
        native_revision=build.REVISION,
        starter=modern,
    )
    if with_draft:
        previous = evaluate(build.historical(root / "historical"))
        if previous["profiles"] != modern["profiles"]:
            raise ValueError("fixed inputs, campaign traces or coverage differ")
        result["historical"] = previous
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-draft",
        action="store_true",
        help="Verify the cached public draft and compare both candidates.",
    )
    args = parser.parse_args(argv)
    try:
        with TemporaryDirectory(prefix="tracebook-geseq-") as directory:
            report = run(Path(directory), with_draft=args.with_draft)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Cannot complete geseq trial. {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
