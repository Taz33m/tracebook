"""CLI for comparisons on explicitly selected engine builds."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from ..events import load_market_events
from .external import ExternalProcessAdapterFactory
from .model import ConformanceConfig, ConformanceError
from .protocol import AdapterFactory
from .revisions import RevisionCase, compare_revisions


def register_compare(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("traces", type=Path, nargs="+", help="Trace files with distinct names.")
    parser.add_argument(
        "--baseline-cmd", required=True, help="Baseline adapter command and arguments."
    )
    parser.add_argument("--baseline-version", help="Require this baseline engine version.")
    parser.add_argument("--candidate-version", help="Require this candidate engine version.")
    parser.add_argument(
        "--repeat", type=int, default=1, help="Require identical evidence across N fresh runs."
    )
    parser.add_argument(
        "--strict", action="store_true", help="Fail even on unchanged candidate disagreements."
    )


def run_compare(
    args: argparse.Namespace, candidate: AdapterFactory, config: ConformanceConfig
) -> int:
    command = shlex.split(args.baseline_cmd)
    if not command:
        raise ConformanceError("--baseline-cmd requires a command")
    baseline = ExternalProcessAdapterFactory(command, timeout_seconds=args.timeout)
    workload = [
        RevisionCase(path.name, tuple(load_market_events(path)), config) for path in args.traces
    ]
    report = compare_revisions(
        workload,
        baseline,
        candidate,
        strict=args.strict,
        repeat=args.repeat,
        baseline_version=args.baseline_version,
        candidate_version=args.candidate_version,
    )
    data = report.to_dict()
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    print(
        " · ".join(f"{n} {key.replace('_', ' ')}" for key, n in data["counts"].items() if n),
        file=sys.stderr,
    )
    return report.exit_code
