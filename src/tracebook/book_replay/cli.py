"""CLI for the isolated L3 book-replay conformance surface."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from importlib import resources
from pathlib import Path
from typing import List, Optional

from .._version import __version__
from .artifacts import OutputReservation, publish_outputs, reserve_outputs
from .campaign import (
    book_replay_trace_seed,
    generate_book_replay_trace,
    run_book_replay_campaign,
)
from .compare import run_book_replay
from .external import ExternalBookReplayAdapterFactory
from .inspection import inspect_book_replay
from .minimize import minimize_book_replay_failure
from .model import (
    PROFILE_NAME,
    BookReplayConfig,
    BookReplayError,
    _event_line,
    _decode_json,
    load_book_replay_events,
    trace_sha256,
)
from .evidence import read_book_replay_evidence
from .revision import (
    BookReplayRevisionComparison,
    compare_book_replay_revisions,
    recheck_book_replay,
)


def _add_candidate_arguments(parser: argparse.ArgumentParser, *, saved_mode: bool = False) -> None:
    parser.add_argument("--timeout", type=float, default=5.0)
    if not saved_mode:
        parser.add_argument(
            "--verify-snapshots",
            action="store_true",
            help="Request and check full snapshots after each matching observation.",
        )
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--candidate-cmd", help="Candidate command as one shell-style string.")
    candidate.add_argument(
        "--candidate",
        nargs=argparse.REMAINDER,
        help="Adapter command and arguments; this must be the final CLI option.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tracebook.book_replay",
        description=(
            "Compare an external L3 order-book mirror without claiming matching-engine "
            "conformance."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample", help="Copy the bundled L3 replay trace.")
    sample.add_argument("destination", help="New directory for the profile trace.")

    generate = commands.add_parser(
        "generate", help="Recreate a single v1 trace as canonical JSONL."
    )
    seed = generate.add_mutually_exclusive_group(required=True)
    seed.add_argument("--trace-seed", type=int, help="Seed of one trace from a campaign report.")
    seed.add_argument("--campaign-seed", type=int, help="Campaign seed paired with --trace-index.")
    generate.add_argument("--trace-index", type=int, help="One-based position in the campaign.")
    generate.add_argument("--events", type=int, required=True, help="Number of events to generate.")
    generate.add_argument("--output", required=True, help="New JSONL file.")
    generate.add_argument("--expect-sha256", help="Publish only if this trace digest matches.")

    inspect = commands.add_parser("inspect", help="Inspect reference queues and fills offline.")
    inspect.add_argument("events", help="L3 JSONL trace.")
    inspect.add_argument(
        "--at-event", type=int, help="Apply this many events (default all, 0 for the initial book)."
    )
    inspect.add_argument(
        "--explain",
        action="store_true",
        help="Show FIFO positions or the individual resting orders behind probe fills.",
    )
    inspect.add_argument("--output", help="New inspection JSON file (default stdout).")

    run = commands.add_parser("run", help="Compare one L3 delta/probe JSONL trace.")
    run.add_argument("events")
    run.add_argument("--output")
    run.add_argument("--profile", choices=[PROFILE_NAME], default=PROFILE_NAME)
    run.add_argument("--control-cmd", help="Compare a baseline revision on the same trace.")
    _add_candidate_arguments(run)

    minimize = commands.add_parser(
        "minimize",
        help="Reduce one divergent L3 trace while preserving its failure category.",
    )
    minimize.add_argument("events")
    minimize.add_argument("--events-output", required=True)
    minimize.add_argument("--output")
    minimize.add_argument("--max-runs", type=int, default=100)
    minimize.add_argument("--profile", choices=[PROFILE_NAME], default=PROFILE_NAME)
    minimize.add_argument(
        "--control-cmd", help="Keep only reductions where this baseline conforms."
    )
    _add_candidate_arguments(minimize)

    campaign = commands.add_parser(
        "campaign",
        help="Generate deterministic L3 traces and minimize the first divergence.",
    )
    campaign.add_argument("--output", required=True)
    campaign.add_argument("--reduced-events-output")
    campaign.add_argument("--seed", type=int, default=1337)
    campaign.add_argument("--traces", type=int, default=25)
    campaign.add_argument("--events-per-trace", type=int, default=100)
    campaign.add_argument("--max-minimize-runs", type=int, default=100)
    campaign.add_argument(
        "--control-cmd", help="Require this mirror to pass every campaign trace and reduction."
    )
    _add_candidate_arguments(campaign)
    recheck = commands.add_parser(
        "recheck", help="Re-evaluate a saved semantic failure against a new revision."
    )
    recheck.add_argument("evidence", help="Saved L3 failure report.")
    recheck.add_argument("--events", help="Original source trace JSONL.")
    recheck.add_argument("--output", help="New JSON file (default stdout).")
    recheck.add_argument("--control-cmd", help="Also retest the baseline against the saved input.")
    recheck.add_argument(
        "--require-same-engine", action="store_true", help="Require the saved candidate metadata."
    )
    recheck.add_argument(
        "--repeat", type=int, default=1, help="Require identical reports in fresh sessions."
    )
    recheck.add_argument(
        "--audit-deletions",
        action="store_true",
        help="Check trigger-preserving single deletions after a reproduction.",
    )
    _add_candidate_arguments(recheck, saved_mode=True)
    extract = commands.add_parser(
        "extract", help="Export a validated failure as replayable JSONL and a standalone report."
    )
    extract.add_argument("evidence", help="Saved L3 failure artifact.")
    extract.add_argument("--events", help="Original JSONL for standalone reports or reductions.")
    extract.add_argument("--events-output", required=True, help="New JSONL file.")
    extract.add_argument("--output", help="Standalone report file (default stdout).")
    return parser


def _candidate_factory(args) -> ExternalBookReplayAdapterFactory:
    command = (
        shlex.split(args.candidate_cmd) if args.candidate_cmd is not None else list(args.candidate)
    )
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise BookReplayError("--candidate requires a command")
    return ExternalBookReplayAdapterFactory(command, timeout_seconds=args.timeout)


def _control_factory(args: argparse.Namespace) -> ExternalBookReplayAdapterFactory:
    command = shlex.split(args.control_cmd)
    if not command:
        raise BookReplayError("--control-cmd requires a command")
    return ExternalBookReplayAdapterFactory(command, timeout_seconds=args.timeout)


def _copy_sample(destination: str) -> Path:
    root = Path(destination)
    target = root / f"{PROFILE_NAME}.jsonl"
    if root.exists() and not root.is_dir():
        raise BookReplayError("sample destination must be a directory")
    source = resources.files("tracebook.book_replay.fixtures").joinpath(f"{PROFILE_NAME}.jsonl")
    with reserve_outputs(str(target)) as outputs:
        publish_outputs([(outputs[str(target)], source.read_bytes())])
    return target


def _generate(args: argparse.Namespace) -> None:
    if (args.campaign_seed is None) != (args.trace_index is None):
        raise BookReplayError("--campaign-seed and --trace-index must be given together")
    seed = (
        args.trace_seed
        if args.trace_seed is not None
        else book_replay_trace_seed(args.campaign_seed, args.trace_index)
    )
    with reserve_outputs(args.output) as outputs:
        events = generate_book_replay_trace(seed, args.events)
        digest = trace_sha256(events)
        if args.expect_sha256 is not None and args.expect_sha256 != digest:
            raise BookReplayError(
                f"expected trace SHA-256 {args.expect_sha256}, generated {digest}"
            )
        publish_outputs([(outputs[args.output], b"".join(_event_line(event) for event in events))])
    print(f"Generated {len(events)} events from trace seed {seed} in {args.output}")
    print(f"Trace SHA-256 {digest}")


def _summarize_failure(payload: dict) -> None:
    """Report the original location, even when the saved trace has been reduced."""
    failure = payload.get("failure")
    source = failure or payload
    original = source.get("original_report") or source
    divergence = original.get("divergence")
    if not divergence:
        return
    trace = f"trace {failure['trace_index']}, " if failure else ""
    location = f"{trace}event {divergence['event_index']} at {divergence['path']}"
    print(f"{divergence['category']} ({divergence['kind']}) at {location}", file=sys.stderr)
    if divergence["category"] == "protocol":
        print(json.dumps(divergence["message"]), file=sys.stderr)
    else:
        expected = json.dumps(divergence["reference"])
        observed = json.dumps(divergence["candidate"])
        print(f"Reference {expected}, candidate {observed}", file=sys.stderr)
    if divergence.get("close_error"):
        print(json.dumps(divergence["close_error"]), file=sys.stderr)
    if "minimized_event_count" in source:
        verdict = "one-minimal" if source["one_minimal"] else "run budget exhausted"
        print(f"Reduced to {source['minimized_event_count']} events ({verdict})", file=sys.stderr)


def _emit(
    payload: dict,
    output: Optional[str],
    outputs: dict[str, OutputReservation],
    *,
    events=None,
    events_output: Optional[str] = None,
) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    files = []
    if events_output is not None and events is not None:
        event_bytes = b"".join(_event_line(event) for event in events)
        files.append((outputs[events_output], event_bytes))
    if output is not None:
        files.append((outputs[output], rendered.encode("utf-8")))
    # Publish the report last so a successful report never precedes its trace.
    publish_outputs(files)
    if output is None:
        print(rendered, end="")
    else:
        print(f"Report written: {Path(output)}")
        _summarize_failure(payload)


def _resolve_path(path: str) -> Path:
    try:
        return Path(path).expanduser().resolve()
    except RuntimeError as exc:
        raise BookReplayError(f"cannot resolve book-replay path: {exc}") from exc


def _require_distinct_paths(*paths: Optional[str]) -> None:
    resolved = [_resolve_path(path) for path in paths if path is not None]
    if len(resolved) != len(set(resolved)) or any(
        left in right.parents or right in left.parents
        for index, left in enumerate(resolved)
        for right in resolved[index + 1 :]
    ):
        raise BookReplayError(
            "input and output paths must be distinct and cannot contain one another"
        )


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "sample":
            target = _copy_sample(args.destination)
            print(f"Book-replay trace copied to: {target}")
            print(f"Profile: {PROFILE_NAME}")
            return 0

        if args.command == "generate":
            _generate(args)
            return 0

        if args.command == "campaign":
            _require_distinct_paths(args.output, args.reduced_events_output)
            with reserve_outputs(args.output, args.reduced_events_output) as outputs:
                campaign = run_book_replay_campaign(
                    _candidate_factory(args),
                    seed=args.seed,
                    traces=args.traces,
                    events_per_trace=args.events_per_trace,
                    max_minimize_runs=args.max_minimize_runs,
                    control_factory=(
                        _control_factory(args) if args.control_cmd is not None else None
                    ),
                    verify_snapshots=args.verify_snapshots,
                )
                _emit(
                    campaign.to_dict(),
                    args.output,
                    outputs,
                    events=campaign.failure.minimization.events if campaign.failure else None,
                    events_output=args.reduced_events_output,
                )
                if campaign.failure is not None and args.reduced_events_output is not None:
                    print(f"Reduced events written: {Path(args.reduced_events_output)}")
            if campaign.failure is None:
                return 0
            return 2 if campaign.failure.minimization.report.operational_failure else 1

        if args.command in {"extract", "recheck"}:
            destination = args.events_output if args.command == "extract" else None
            _require_distinct_paths(args.evidence, args.events, args.output, destination)
            with reserve_outputs(args.output, destination) as outputs:
                payload = _decode_json(_resolve_path(args.evidence).read_text(encoding="utf-8"))
                source = (
                    load_book_replay_events(str(_resolve_path(args.events)))
                    if args.events
                    else None
                )
                saved = read_book_replay_evidence(payload, source)
                if args.command == "extract":
                    standalone = (
                        BookReplayRevisionComparison(saved.control, saved.report).to_dict()
                        if saved.control
                        else saved.report.to_dict()
                    )
                    _emit(
                        standalone,
                        args.output,
                        outputs,
                        events=saved.events,
                        events_output=destination,
                    )
                    print(f"Extracted {len(saved.events)} events to {destination}", file=sys.stderr)
                    return 0
                result = recheck_book_replay(
                    saved,
                    _candidate_factory(args),
                    control_factory=(
                        _control_factory(args) if args.control_cmd is not None else None
                    ),
                    require_same_engine=args.require_same_engine,
                    repeat=args.repeat,
                    audit_deletions=args.audit_deletions,
                )
                _emit(result, args.output, outputs)
                if args.output:
                    print(f"Recheck {result['verdict']}", file=sys.stderr)
                return result["exit_code"]
        events_path = _resolve_path(args.events)
        events_output = args.events_output if args.command == "minimize" else None
        _require_distinct_paths(str(events_path), args.output, events_output)
        with reserve_outputs(args.output, events_output) as outputs:
            if args.command == "run" and args.control_cmd is not None:
                comparison = compare_book_replay_revisions(
                    load_book_replay_events(str(events_path)),
                    _control_factory(args),
                    _candidate_factory(args),
                    trace_name=str(events_path),
                    verify_snapshots=args.verify_snapshots,
                )
                _emit(comparison.to_dict(), args.output, outputs)
                if args.output is not None:
                    print(f"Revision verdict {comparison.verdict}", file=sys.stderr)
                    for role, report in (
                        ("Control", comparison.control),
                        ("Candidate", comparison.candidate),
                    ):
                        if report.divergence:
                            print(role, file=sys.stderr)
                            _summarize_failure(report.to_dict())
                return comparison.exit_code
            if args.command == "inspect":
                inspection = inspect_book_replay(
                    load_book_replay_events(str(events_path)),
                    at_event=args.at_event,
                    explain=args.explain,
                    trace_name=str(events_path),
                )
                _emit(inspection, args.output, outputs)
                return 0
            if args.command == "minimize":
                minimization = minimize_book_replay_failure(
                    load_book_replay_events(str(events_path)),
                    _candidate_factory(args),
                    config=BookReplayConfig(args.profile),
                    max_runs=args.max_runs,
                    control_factory=(
                        _control_factory(args) if args.control_cmd is not None else None
                    ),
                    verify_snapshots=args.verify_snapshots,
                    trace_name=str(events_path),
                )
                _emit(
                    minimization.to_dict(),
                    args.output,
                    outputs,
                    events=minimization.events,
                    events_output=args.events_output,
                )
                print(f"Minimized events written: {Path(args.events_output)}", file=sys.stderr)
                return 2 if minimization.report.operational_failure else 1
            report = run_book_replay(
                load_book_replay_events(str(events_path)),
                _candidate_factory(args),
                config=BookReplayConfig(args.profile),
                verify_snapshots=args.verify_snapshots,
                trace_name=str(events_path),
            )
            _emit(report.to_dict(), args.output, outputs)
        if report.operational_failure:
            return 2
        return 0 if report.conformant else 1
    except (BookReplayError, OSError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


__all__ = ["main"]
