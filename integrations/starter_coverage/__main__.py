"""Repeat the local starter control study. No external candidate or uploaded trace."""

from __future__ import annotations

import argparse
import json
import subprocess  # nosec B404
import sys

from tracebook.conformance.reference import ReferenceEngineAdapter

from .native import native_engine
from .study import compare_sets


def describe(study: dict) -> str:
    peer = study["engine"]
    lines = [f"{peer['name']} {peer['version']}  |  One injected fault per run"]
    for name, group in study["groups"].items():
        score = group["binding"]
        guards = group["runtime"]
        lines.append(
            f"{name:8}  {len(group['cases']):2} cases  {group['events']:2} events  "
            f"{len(score['detected']):2}/{score['total']} binding faults detected  "
            f"{len(guards['detected'])}/{guards['total']} runtime errors detected"
        )
    missed = study["groups"]["extended"]["binding"]["escaped"]
    lines.append("Extended misses  " + (", ".join(missed) or "none"))
    lines.append("Excluded  " + ", ".join(study["excluded"]))
    lines.append("These counts apply only to the tested controls. Use --json for every result.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include per-control evidence.")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Dry run on an in-process reference test double. Skips Go.",
    )
    args = parser.parse_args(argv)
    try:
        if args.simulate:
            result = compare_sets(ReferenceEngineAdapter)
        else:
            with native_engine() as factory:
                result = compare_sets(factory)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Cannot measure starter controls. {exc}", file=sys.stderr)
        return 2
    result["simulation"] = args.simulate
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else describe(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
