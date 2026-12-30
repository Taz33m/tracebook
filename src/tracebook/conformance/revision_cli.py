"""CLI for comparisons on explicitly selected engine builds."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from ..events import load_market_events
from .campaign import (
    CAMPAIGN_GENERATOR_VERSION,
    _trace_seed,
    _validated_campaign_parameters,
    campaign_profile_names,
    generate_campaign_trace,
    get_campaign_profile,
)
from .suite import load_conformance_suite
from .external import ExternalProcessAdapterFactory
from .model import ConformanceConfig, ConformanceError
from .protocol import AdapterFactory
from .revision_bundle import new_output, write_comparison, verification_root, verify_comparison
from .revision_reduce import reduce_comparison
from .revisions import RevisionCase, compare_revisions


def register_compare(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite", type=Path, help="Use every pinned case and its own configuration."
    )
    parser.add_argument(
        "--profile",
        choices=campaign_profile_names(),
        help="Generate identical seeded campaign inputs for both builds.",
    )
    parser.add_argument(
        "--reduce-trials",
        type=int,
        metavar="N",
        help="Try up to N paired deletions per changed case, then verify the result.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, help="Number of generated traces.")
    parser.add_argument("--events-per-trace", type=int)
    parser.add_argument("traces", type=Path, nargs="*", help="Trace files with distinct names.")
    parser.add_argument(
        "--baseline-cmd", required=True, help="Baseline adapter command and arguments."
    )
    artifacts = parser.add_mutually_exclusive_group()
    artifacts.add_argument(
        "--verify",
        type=Path,
        metavar="DIR",
        help="Rebuild evidence from supplied inputs and check every saved output.",
    )
    artifacts.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for the report and both local replays per case.",
    )
    parser.add_argument("--baseline-version", help="Require this baseline engine version.")
    parser.add_argument("--candidate-version", help="Require this candidate engine version.")
    parser.add_argument(
        "--repeat", type=int, default=1, help="Require identical evidence across N fresh runs."
    )
    parser.add_argument(
        "--strict", action="store_true", help="Fail even on unchanged candidate disagreements."
    )


def workload_from_args(args: argparse.Namespace) -> tuple[list[RevisionCase], dict]:
    if sum(map(bool, (args.traces, args.suite, args.profile))) != 1:
        raise ConformanceError("choose exactly one input: trace files, --suite or --profile")
    matching = {
        "matching_algorithm": args.algorithm,
        "self_trade_policy": args.self_trade_policy,
        "tick_size": args.tick_size,
        "quantity_decimal_places": args.quantity_decimal_places,
    }
    overrides = {k: v for k, v in matching.items() if v is not None}
    if overrides and not args.traces:
        raise ConformanceError("matching options apply only to trace files")
    generation = (args.seed, args.count, args.events_per_trace)
    if args.profile:
        if None in generation:
            raise ConformanceError("--profile requires --seed, --count and --events-per-trace")
        seed, count, size, _ = _validated_campaign_parameters(*generation, 1)
        profile = get_campaign_profile(args.profile)
        cases = [
            RevisionCase(
                f"campaign:{profile.name}:{i}",
                generate_campaign_trace(profile, _trace_seed(seed, i), size),
                profile.config,
            )
            for i in range(1, count + 1)
        ]
        return cases, dict(
            kind="campaign",
            profile=profile.name,
            seed=seed,
            count=count,
            events_per_trace=size,
            generator_version=CAMPAIGN_GENERATOR_VERSION,
        )
    if any(x is not None for x in generation):
        raise ConformanceError("generation options require --profile")
    if args.suite:
        suite = load_conformance_suite(args.suite)
        return [RevisionCase(c.name, tuple(c.load_events()), c.config) for c in suite.cases], dict(
            kind="suite", suite_id=suite.suite_id, suite_hash=suite.suite_hash
        )
    config = ConformanceConfig.from_dict(overrides)
    return [RevisionCase(p.name, tuple(load_market_events(p)), config) for p in args.traces], dict(
        kind="files"
    )


def run_compare(args: argparse.Namespace, candidate: AdapterFactory) -> int:
    if args.reduce_trials is not None and args.reduce_trials < 1:
        raise ConformanceError("--reduce-trials must be positive")
    command = shlex.split(args.baseline_cmd)
    if not command:
        raise ConformanceError("--baseline-cmd requires a command")
    baseline = ExternalProcessAdapterFactory(command, timeout_seconds=args.timeout)
    destination = new_output(args.output_dir) if args.output_dir else None
    previous = verification_root(args.verify) if args.verify else None
    workload, source = workload_from_args(args)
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
    data["source"] = source
    reductions = {}
    if args.reduce_trials is not None:
        data["max_trials_per_change"] = args.reduce_trials
        for row, pair in zip(data["cases"], report.cases):
            if pair.status not in ("fixed", "regression", "changed_failure"):
                continue
            reduced = reduce_comparison(pair, baseline, candidate, args.reduce_trials)
            row["reduction"] = reduced.to_dict()
            reductions[row["case_id"]] = reduced
    if destination:
        write_comparison(destination, report, data, reductions)
    if previous:
        verify_comparison(previous, report, data, reductions)
        print("All saved comparison files match the fresh runs.", file=sys.stderr)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    print(
        " · ".join(f"{n} {key.replace('_', ' ')}" for key, n in data["counts"].items() if n),
        file=sys.stderr,
    )
    return report.exit_code
