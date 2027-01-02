"""Command-line interface for external-engine conformance and trace reduction."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional

from ..agent import cli as agent_cli
from ..recording import cli as recording_cli, demo, state_cli
from ..scaffold import depth, doctor, cli as scaffold_cli
from ..snapshots import reference as snapshot_reference
from ..snapshots import cli as snapshot_cli
from .._paths import paths_overlap
from .._version import __version__
from ..core.order import SelfTradePolicy
from ..events import load_market_events
from .campaign import (
    _CampaignOutputReservation,
    campaign_profile_names,
    run_campaign,
    write_campaign_corpus,
)
from .compare import ReplayStep, run_conformance
from .evidence import prepare_evidence_workspace, write_evidence_manifest
from . import evidence_diff
from .external import AdapterProtocolError, ExternalProcessAdapterFactory
from .exit_codes import exit_code_for_artifact
from .fifo_proof import run_fifo_proof
from .investigate import investigate
from .junit import write_junit
from .minimize import DEFAULT_MINIMIZE_RUNS, minimize_failing_trace
from .model import (
    ConformanceConfig,
    ConformanceError,
    PinnedCandidateIdentity,
    canonical_event_jsonl_line,
)
from .pair import qualify_pair
from .qualification import _QualificationOutputReservation, run_qualification
from .replay import render_window
from .revision_cli import register_compare, run_compare
from .replay_markdown import REPLAY_WINDOW, render_replay
from .reproduce import (
    load_failure_metadata,
    reproduction_config,
    run_reproduction,
)
from .verify_reduction import verify_reduction
from .suite import (
    BUNDLED_SUITE_VERSIONS,
    LATEST_BUNDLED_SUITE_VERSION,
    copy_bundled_conformance_suite,
    load_conformance_suite,
    run_conformance_suite,
)


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--algorithm", choices=["fifo", "pro_rata"], default="fifo")
    parser.add_argument("--tick-size", type=float, default=0.01)
    parser.add_argument(
        "--self-trade-policy",
        choices=[policy.name for policy in SelfTradePolicy],
        default=SelfTradePolicy.NONE.name,
    )
    parser.add_argument("--quantity-decimal-places", type=int, default=12)


def _add_candidate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument(
        "--candidate-name",
        help="Task-pinned candidate name expected in the ready frame.",
    )
    parser.add_argument(
        "--candidate-revision",
        help="Task-pinned revision expected in the ready frame.",
    )
    parser.add_argument(
        "--candidate-snapshot",
        help="Task-pinned snapshot ID expected in the ready frame.",
    )
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument(
        "--candidate-cmd",
        help="Candidate command as one shell-style string.",
    )
    candidate.add_argument(
        "--candidate",
        nargs=argparse.REMAINDER,
        help="Adapter command and arguments; this must be the final CLI option.",
    )


def _build_parser(prog: str = "tracebook-conformance") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Compare an external matching engine with Tracebook's reference semantics.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser(
        "doctor", help="Exercise generated adapter checks in fresh processes."
    )
    check.add_argument("project", type=Path, help="Starter directory with its generated checks.")
    check.add_argument(
        "--json", action="store_true", help="Emit structured per-operation diagnostics."
    )
    check.add_argument(
        "--extended",
        action="store_true",
        help="Also test identity, market isolation, level sweeps and lifecycle edge cases.",
    )
    check.add_argument(
        "--only",
        action="append",
        default=[],
        choices=doctor.check_names(),
        help="Run only the selected case. Repeat to select several.",
    )
    _add_candidate_arguments(check)
    _add_candidate_arguments(depth.register(commands))
    scaffold_cli.register(commands)
    recording_cli.add_commands(commands)
    state_cli.register(commands)
    agent_cli.register(commands)
    demo.register(commands)
    snapshot_cli.register(commands)
    _add_config_arguments(snapshot_reference.register(commands))
    proof = commands.add_parser(
        "fifo-proof", help="Reduce and replay the historical Flash FIFO failure."
    )
    proof.add_argument(
        "--output",
        type=Path,
        default=Path("fifo-proof.jsonl"),
        help="New file for the verified four-event JSONL (default: fifo-proof.jsonl).",
    )

    sample = commands.add_parser("sample", help="Copy the bundled adversarial suite.")
    sample.add_argument("destination")
    sample.add_argument(
        "--suite-version",
        choices=BUNDLED_SUITE_VERSIONS,
        default=LATEST_BUNDLED_SUITE_VERSION,
        help=f"Bundled suite version to copy (default: {LATEST_BUNDLED_SUITE_VERSION}).",
    )

    run = commands.add_parser("run", help="Compare one normalized event trace.")
    run.add_argument("events")
    run.add_argument("--output")
    run.add_argument("--junit-output")
    run.add_argument(
        "--markdown-output",
        help="Write a GitHub-readable replay of the last eight compared events.",
    )
    run.add_argument("--replay-output", help="Write the last eight comparisons as viewer JSON.")
    _add_config_arguments(run)
    _add_candidate_arguments(run)

    comparison = commands.add_parser("compare", help="Check for regressions between two adapters.")
    register_compare(comparison)
    _add_candidate_arguments(comparison)
    _add_config_arguments(comparison)
    comparison.set_defaults(
        algorithm=None, tick_size=None, self_trade_policy=None, quantity_decimal_places=None
    )

    suite = commands.add_parser("suite", help="Run every case in a suite directory.")
    suite.add_argument("suite")
    suite.add_argument("--output")
    suite.add_argument("--junit-output")
    _add_candidate_arguments(suite)

    minimize = commands.add_parser(
        "minimize", help="Reduce a divergent trace to a smaller reproducer."
    )
    minimize.add_argument("events")
    minimize.add_argument("--events-output", required=True)
    minimize.add_argument("--output")
    minimize.add_argument("--junit-output")
    minimize.add_argument("--max-runs", type=int, default=DEFAULT_MINIMIZE_RUNS)
    minimize.add_argument(
        "--control-cmd",
        help="Only retain failures that pass against this second adapter command.",
    )
    _add_config_arguments(minimize)
    _add_candidate_arguments(minimize)

    review = commands.add_parser(
        "investigate", help="Minimize, recheck and export both replays into a new directory."
    )
    review.add_argument("events")
    review.add_argument("--output-dir", required=True)
    review.add_argument("--control-cmd", required=True)
    review.add_argument("--max-runs", type=int, default=DEFAULT_MINIMIZE_RUNS)
    _add_config_arguments(review)
    _add_candidate_arguments(review)

    verify = commands.add_parser(
        "verify-reduction", help="Rebuild and compare a saved paired minimization report."
    )
    verify.add_argument("original")
    verify.add_argument("reduced")
    verify.add_argument("report")
    verify.add_argument("--control-cmd", required=True)
    verify.add_argument(
        "--max-runs",
        type=int,
        default=DEFAULT_MINIMIZE_RUNS,
        help="Highest saved candidate budget to allow (default 100).",
    )
    verify.add_argument(
        "--audit-deletions",
        action="store_true",
        help="After verification, test each single deletion against both adapters.",
    )
    _add_candidate_arguments(verify)

    campaign = commands.add_parser(
        "campaign",
        help="Generate deterministic traces and minimize the first divergence.",
    )
    campaign_output = campaign.add_mutually_exclusive_group(required=True)
    campaign_output.add_argument("--output-dir")
    campaign_output.add_argument("--corpus-dir")
    campaign.add_argument(
        "--profile",
        choices=campaign_profile_names(),
        default="fifo-limit-v1",
    )
    campaign.add_argument("--seed", type=int, default=1337)
    campaign.add_argument("--traces", type=int, default=25)
    campaign.add_argument("--events-per-trace", type=int, default=100)
    campaign.add_argument("--max-minimize-runs", type=int, default=100)
    campaign.add_argument(
        "--stop-after-first",
        action="store_true",
        help="Stop after the first divergence (the current campaign contract).",
    )
    campaign.add_argument("--junit-output")
    _add_candidate_arguments(campaign)

    qualify = commands.add_parser(
        "qualify",
        help="Produce one profile-scoped fixed-plus-generated evidence bundle.",
    )
    qualify.add_argument("--output-dir", required=True)
    qualify.add_argument(
        "--suite-version",
        choices=BUNDLED_SUITE_VERSIONS,
        default=LATEST_BUNDLED_SUITE_VERSION,
    )
    qualify.add_argument(
        "--profile",
        choices=campaign_profile_names(),
        default="fifo-limit-v1",
    )
    qualify.add_argument("--seed", type=int, default=1337)
    qualify.add_argument("--traces", type=int, default=25)
    qualify.add_argument("--events-per-trace", type=int, default=200)
    qualify.add_argument("--max-minimize-runs", type=int, default=100)
    qualify.add_argument("--junit-output")
    _add_candidate_arguments(qualify)

    pair = commands.add_parser(
        "qualify-pair", help="Build and verify two fresh FIFO runs at a pinned Git commit."
    )
    pair.add_argument("repository", help="Candidate Git URL or local repository path.")
    pair.add_argument(
        "--adapter",
        required=True,
        type=Path,
        help="An executable adapter or a directory with an executable build or launch entry point.",
    )
    pair.add_argument(
        "--candidate-name", required=True, help="Expected name in the adapter handshake."
    )
    pair.add_argument("--candidate-revision", required=True, help="Full Git commit hash.")
    pair.add_argument(
        "--tag", help="Fetch this tag and verify that it identifies the pinned commit."
    )
    pair.add_argument(
        "--workspace",
        required=True,
        type=Path,
        help="New directory for both captures and their manifest.",
    )
    pair.add_argument(
        "--timeout", type=float, default=10.0, help="Adapter response timeout in seconds."
    )

    pair.add_argument(
        "--build-timeout",
        type=float,
        default=300.0,
        help="Timeout for each adapter build in seconds (default 300).",
    )

    reproduce = commands.add_parser(
        "reproduce",
        help="Replay a saved reduced failure and verify its exact divergence.",
    )
    reproduce.add_argument("events")
    reproduce.add_argument("--metadata")
    reproduce.add_argument("--output")
    reproduce.add_argument("--junit-output")
    _add_config_arguments(reproduce)
    _add_candidate_arguments(reproduce)

    evidence_diff.register_subcommand(commands)
    evidence_init = commands.add_parser(
        "evidence-init",
        help="Create two clean roots for a captured qualification pair.",
    )
    evidence_init.add_argument("candidate_source")
    evidence_init.add_argument("--workspace", required=True)
    evidence_init.add_argument("--candidate-name", required=True)
    evidence_init.add_argument("--candidate-revision", required=True)
    evidence_init.add_argument("--expected-snapshot")

    evidence_verify = commands.add_parser(
        "evidence-verify",
        help="Verify two captured qualification bundles and write one manifest.",
    )
    evidence_verify.add_argument("plan")
    evidence_verify.add_argument("--output")
    evidence_verify.add_argument(
        "--expected-revision", help="Reject a packet for a different candidate revision."
    )
    return parser


def _candidate_factory(args) -> ExternalProcessAdapterFactory:
    command = (
        shlex.split(args.candidate_cmd) if args.candidate_cmd is not None else list(args.candidate)
    )
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ConformanceError("--candidate requires a command")
    identity_values = (
        args.candidate_name,
        args.candidate_revision,
        args.candidate_snapshot,
    )
    if any(value is not None for value in identity_values) and not all(
        value is not None for value in identity_values
    ):
        raise ConformanceError(
            "--candidate-name, --candidate-revision, and --candidate-snapshot "
            "must be provided together"
        )
    expected_identity = (
        PinnedCandidateIdentity(
            name=args.candidate_name,
            revision=args.candidate_revision,
            snapshot_id=args.candidate_snapshot,
        )
        if all(value is not None for value in identity_values)
        else None
    )
    return ExternalProcessAdapterFactory(
        command,
        timeout_seconds=args.timeout,
        expected_identity=expected_identity,
    )


def _control_factory(args) -> ExternalProcessAdapterFactory:
    command = shlex.split(args.control_cmd)
    if not command:
        raise ConformanceError("--control-cmd requires a command")
    return ExternalProcessAdapterFactory(command, timeout_seconds=args.timeout)


def _config(args) -> ConformanceConfig:
    return ConformanceConfig(
        matching_algorithm=args.algorithm,
        tick_size=args.tick_size,
        self_trade_policy=SelfTradePolicy[args.self_trade_policy],
        quantity_decimal_places=args.quantity_decimal_places,
    )


def _emit_report(report: dict, output: Optional[str]) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output:
        path = Path(output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
        print(f"Report written: {path}")
    else:
        print(rendered, end="")


def _emit_junit(report: dict, output: Optional[str]) -> None:
    if output:
        path = write_junit(report, output)
        print(f"JUnit report written: {path}", file=sys.stderr)


def _write_events(events, output: str) -> None:
    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for event in events:
            handle.write(canonical_event_jsonl_line(event))


def _require_distinct_paths(*paths: Optional[str]) -> None:
    if paths_overlap(paths):
        raise ConformanceError("input and output paths must be distinct")


def _require_path_outside_directories(
    path: Optional[str],
    *directories: Optional[str],
) -> None:
    if path is None:
        return
    resolved_path = Path(path).expanduser().resolve()
    for directory in directories:
        if directory is None:
            continue
        resolved_directory = Path(directory).expanduser().resolve()
        if resolved_path == resolved_directory or resolved_directory in resolved_path.parents:
            raise ConformanceError("JUnit output must be outside artifact directories")


def short_main(argv: Optional[List[str]] = None) -> int:
    """Use the same parser and retain the name a user invoked."""
    return main(argv, prog="tracebook")


def main(argv: Optional[List[str]] = None, *, prog: str = "tracebook-conformance") -> int:
    parser = _build_parser(prog)
    args = parser.parse_args(argv)
    try:
        if args.command == "scaffold":
            return scaffold_cli.run(args)
        if args.command == "agent":
            return agent_cli.run(args)
        if args.command == "demo":
            return demo.run(args)
        if args.command == "check-state":
            return state_cli.run(args)
        if args.command == "record":
            return recording_cli.run(args)
        if args.command == "probe-depth":
            return depth.run(args, _candidate_factory(args))
        if args.command == "doctor":
            return doctor.run(args, _candidate_factory(args))
        if args.command == "snapshot":
            return snapshot_reference.run(args, _config(args))
        if args.command == "diff":
            return snapshot_cli.run(args)
        if args.command == "fifo-proof":
            run_fifo_proof(args.output)
            return 0
        if args.command == "sample":
            suite = copy_bundled_conformance_suite(
                args.destination,
                suite_version=args.suite_version,
            )
            print(f"Conformance suite copied to: {suite.root}")
            print(f"Suite id: {suite.suite_id}")
            print(f"Cases: {len(suite.cases)}")
            return 0
        if args.command == "evidence-diff":
            return evidence_diff.handle_command(args)
        if args.command == "evidence-init":
            plan_path = prepare_evidence_workspace(
                args.candidate_source,
                args.workspace,
                candidate_name=args.candidate_name,
                candidate_revision=args.candidate_revision,
                expected_snapshot=args.expected_snapshot,
            )
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            print(f"Evidence plan written: {plan_path}")
            print(f"Candidate snapshot: {plan['candidate']['snapshot_id']}")
            for run in plan["runs"]:
                print(
                    f"{run['run_id']}: candidate={run['candidate_root']} "
                    f"qualification={run['qualification_dir']}"
                )
            return 0
        if args.command == "qualify-pair":
            artifact, status = qualify_pair(
                args.repository,
                args.adapter,
                args.workspace,
                candidate_name=args.candidate_name,
                revision=args.candidate_revision,
                tag=args.tag,
                timeout=args.timeout,
                build_timeout=args.build_timeout,
            )
            if status:
                print(f"Qualification failed. Report: {artifact}", file=sys.stderr)
            else:
                print(f"Verified evidence manifest: {artifact}")
            return status
        if args.command == "evidence-verify":
            manifest_path = write_evidence_manifest(
                args.plan, args.output, expected_revision=args.expected_revision
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            print(f"Evidence manifest written: {manifest_path}")
            print(f"Manifest: {manifest['manifest_id']}")
            print(f"Qualification: {manifest['runs'][0]['qualification_id']}")
            print("Evidence pair: PASS")
            return 0
        if args.command == "run":
            _require_distinct_paths(
                args.events,
                args.output,
                args.junit_output,
                args.markdown_output,
                args.replay_output,
            )
            steps: deque[ReplayStep] = deque(maxlen=REPLAY_WINDOW)
            single_report = run_conformance(
                load_market_events(args.events),
                _candidate_factory(args),
                config=_config(args),
                trace_name=str(Path(args.events)),
                on_step=steps.append if args.markdown_output or args.replay_output else None,
            )
            payload = single_report.to_dict()
            _emit_report(payload, args.output)
            _emit_junit(payload, args.junit_output)
            if args.replay_output:
                viewer = Path(args.replay_output).expanduser()
                viewer.parent.mkdir(parents=True, exist_ok=True)
                viewer.write_text(
                    json.dumps(render_window(single_report, steps), indent=2, allow_nan=False)
                    + "\n",
                    encoding="utf-8",
                )
            if args.markdown_output:
                replay_path = Path(args.markdown_output).expanduser()
                replay_path.parent.mkdir(parents=True, exist_ok=True)
                replay_path.write_text(render_replay(single_report, steps), encoding="utf-8")
            return exit_code_for_artifact(payload)
        if args.command == "compare":
            return run_compare(args, _candidate_factory(args))
        if args.command == "suite":
            suite_path = Path(args.suite)
            suite_manifest = suite_path / "manifest.json" if suite_path.is_dir() else suite_path
            loaded_suite = load_conformance_suite(args.suite)
            _require_distinct_paths(
                str(suite_manifest),
                *(str(case.events_path) for case in loaded_suite.cases),
                args.output,
                args.junit_output,
            )
            suite_report = run_conformance_suite(loaded_suite, _candidate_factory(args))
            _emit_report(suite_report, args.output)
            _emit_junit(suite_report, args.junit_output)
            return exit_code_for_artifact(suite_report)
        if args.command == "investigate":
            bundle = investigate(
                load_market_events(args.events),
                _config(args),
                _candidate_factory(args),
                _control_factory(args),
                Path(args.output_dir),
                args.max_runs,
            )
            _emit_report(bundle, None)
            return 0
        if args.command == "verify-reduction":
            verification = verify_reduction(
                load_market_events(args.original),
                load_market_events(args.reduced),
                Path(args.report),
                _candidate_factory(args),
                _control_factory(args),
                audit_deletions=args.audit_deletions,
                max_runs=args.max_runs,
            )
            _emit_report(verification, None)
            return 0 if verification["verified"] else 1
        if args.command == "minimize":
            _require_distinct_paths(
                args.events,
                args.events_output,
                args.output,
                args.junit_output,
            )
            minimization_result = minimize_failing_trace(
                load_market_events(args.events),
                _candidate_factory(args),
                control_factory=_control_factory(args) if args.control_cmd is not None else None,
                config=_config(args),
                max_runs=args.max_runs,
                trace_name=str(Path(args.events)),
            )
            _write_events(minimization_result.events, args.events_output)
            payload = minimization_result.to_dict()
            _emit_report(payload, args.output)
            _emit_junit(payload, args.junit_output)
            result = minimization_result
            minimality = "one-minimal" if result.one_minimal else "budget exhausted"
            summary = (
                f"{result.original_event_count} → {len(result.events)} events "
                f"({result.target_category}, {minimality}). {result.runs} candidate runs"
            )
            if result.control:
                summary += (
                    f", {result.control.runs} control runs, "
                    f"{result.control.rejected} shared failures rejected"
                )
            print(f"{summary}. Saved {args.events_output}", file=sys.stderr)
            return exit_code_for_artifact(payload)
        if args.command == "campaign":
            _require_distinct_paths(args.output_dir, args.corpus_dir)
            _require_path_outside_directories(
                args.junit_output,
                args.output_dir,
                args.corpus_dir,
            )
            candidate_factory = _candidate_factory(args)
            with ExitStack() as stack:
                reservation = (
                    stack.enter_context(_CampaignOutputReservation(args.output_dir))
                    if args.output_dir is not None
                    else None
                )
                campaign_result = run_campaign(
                    candidate_factory,
                    profile=args.profile,
                    seed=args.seed,
                    traces=args.traces,
                    events_per_trace=args.events_per_trace,
                    max_minimize_runs=args.max_minimize_runs,
                )
                if reservation is not None:
                    report_path = reservation.write(campaign_result)
                else:
                    report_path = write_campaign_corpus(campaign_result, args.corpus_dir)
            payload = campaign_result.to_dict()
            _emit_junit(payload, args.junit_output)
            print(f"Campaign report written: {report_path}")
            print(
                f"Traces completed: {len(campaign_result.traces)}/"
                f"{campaign_result.requested_traces}"
            )
            coverage = campaign_result.semantic_coverage
            print(
                f"Semantic coverage: {len(coverage.covered_capabilities)}/"
                f"{len(coverage.expected_capabilities)} capabilities"
            )
            if campaign_result.failure is not None:
                failure = campaign_result.failure
                reduced_path = report_path.parent / "reduced.jsonl"
                print(f"Divergence detected at original event {len(failure.original_events)}")
                print(f"Failure class: {failure.failure_class}")
                print(f"Original trace: {len(failure.original_events)} events")
                print(f"Reduced reproducer: {len(failure.minimization.events)} events")
                print(f"Campaign seed: {campaign_result.seed}")
                print(f"Campaign hash: {campaign_result.campaign_id}")
                print(f"Failure id: {campaign_result.failure_id}")
                print(f"Reduced trace: {reduced_path}")
            return exit_code_for_artifact(payload)
        if args.command == "qualify":
            _require_path_outside_directories(args.junit_output, args.output_dir)
            with _QualificationOutputReservation(args.output_dir) as qualification_reservation:
                qualification = run_qualification(
                    _candidate_factory(args),
                    profile=args.profile,
                    suite_version=args.suite_version,
                    seed=args.seed,
                    traces=args.traces,
                    events_per_trace=args.events_per_trace,
                    max_minimize_runs=args.max_minimize_runs,
                )
                report_path = qualification_reservation.write(qualification)
            payload = qualification.to_dict()
            _emit_junit(payload, args.junit_output)
            coverage = qualification.campaign.semantic_coverage
            print(f"Qualification report written: {report_path}")
            print(f"Profile: {qualification.profile.name}")
            print(
                f"Fixed cases: {qualification.fixed_cases_passed}/"
                f"{len(qualification.selected_cases)}"
            )
            print(
                f"Campaign traces: {len(qualification.campaign.traces)}/"
                f"{qualification.campaign.requested_traces}"
            )
            print(
                f"Semantic coverage: {len(coverage.covered_capabilities)}/"
                f"{len(coverage.expected_capabilities)} capabilities"
            )
            print(f"Qualification: {'PASS' if qualification.qualified else 'FAIL'}")
            if qualification.campaign.failure is not None:
                failure = qualification.campaign.failure
                print(f"Divergence detected at original event {len(failure.original_events)}")
                print(f"Failure class: {failure.failure_class}")
                print(f"Reduced reproducer: {len(failure.minimization.events)} events")
                print(f"Reduced trace: {report_path.parent / 'reduced.jsonl'}")
            return exit_code_for_artifact(payload)
        if args.command == "reproduce":
            sibling = Path(args.events).expanduser().with_name("failure.json")
            metadata_path = args.metadata or (str(sibling) if sibling.is_file() else None)
            _require_distinct_paths(
                args.events,
                args.metadata or str(sibling),
                args.output,
                args.junit_output,
            )
            metadata = load_failure_metadata(metadata_path) if metadata_path is not None else None
            events = load_market_events(args.events)
            reproduction_result = run_reproduction(
                events,
                _candidate_factory(args),
                config=reproduction_config(metadata, _config(args)),
                expected=metadata,
                trace_name=str(Path(args.events)),
            )
            payload = reproduction_result.to_dict()
            if args.output:
                _emit_report(payload, args.output)
            _emit_junit(payload, args.junit_output)
            original_event = payload.get("original_divergence_event")
            if original_event is not None:
                print(f"Divergence detected at original event {original_event}")
            print(f"Failure class: {reproduction_result.failure_class}")
            print(f"Reduced reproducer: {len(events)} events")
            if payload.get("campaign_seed") is not None:
                print(f"Campaign seed: {payload['campaign_seed']}")
            if payload.get("campaign_id") is not None:
                print(f"Campaign hash: {payload['campaign_id']}")
            print(
                "Reproduction: exact match"
                if reproduction_result.reproduced
                else "Reproduction: mismatch"
            )
            return exit_code_for_artifact(payload)
        parser.error(f"unknown command: {args.command}")
    except KeyboardInterrupt:
        print("Conformance operation interrupted.", file=sys.stderr)
        return 130
    except (AdapterProtocolError, ConformanceError, OSError, ValueError) as exc:
        print(f"Conformance operation failed: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
