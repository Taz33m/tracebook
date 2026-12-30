"""Read-only comparison of independently pinned qualification workspaces."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from .evidence import (
    MANIFEST_FILENAME,
    PLAN_FILENAME,
    _StoppedRun,
    _check_saved_manifest,
    _content_id,
    _publish_evidence_file,
    _reference_workload,
    _required_text,
    _sha256_id,
    _verify_loaded_plan,
    load_evidence_plan,
)
from .evidence_failures import check_failure
from .exit_codes import OPERATIONAL_FAILURE, exit_code_for_artifact
from .model import ConformanceError, first_difference


@dataclass(frozen=True)
class Capture:
    root: Path
    plan: dict
    manifest: dict | None
    qualification: dict
    saved: bool
    inventory: dict
    failed_run: str | None = None


def load_capture(
    path: str | Path,
    *,
    revision: str,
    snapshot: str | None = None,
    manifest_id: str | None = None,
) -> Capture:
    """Accept a workspace, its plan, or the exact saved manifest to recheck."""
    source = Path(path).expanduser()
    if source.is_symlink():
        raise ConformanceError(f"evidence input must not be a symbolic link: {source}")
    directory = source.is_dir()
    root = source if directory else source.parent
    plan_path, plan = load_evidence_plan(root / PLAN_FILENAME)
    if revision != _required_text(revision, "revision"):
        raise ConformanceError("revision must not contain surrounding whitespace")
    if (
        snapshot is not None
        and _sha256_id(snapshot, "snapshot") != plan["candidate"]["snapshot_id"]
    ):
        raise ConformanceError("candidate snapshot differs from requested snapshot")
    inventory: dict = {}
    explicit = not directory and source.name != PLAN_FILENAME
    saved = source if explicit else root / MANIFEST_FILENAME
    check_saved = explicit or saved.exists() or saved.is_symlink()
    try:
        verified = _verify_loaded_plan(
            plan_path,
            plan,
            revision,
            inventory=inventory,
            inspect_failure=not check_saved,
        )
    except _StoppedRun as failure:
        if manifest_id is not None:
            raise ConformanceError(
                f"{failure.run_id} stopped, cannot verify requested manifest ID"
            ) from failure
        check_failure(failure, plan)
        return Capture(
            plan_path.parent, plan, None, failure.report, False, inventory, failure.run_id
        )
    manifest = verified.manifest
    if (
        manifest_id is not None
        and _sha256_id(manifest_id, "manifest ID") != manifest["manifest_id"]
    ):
        raise ConformanceError("fresh manifest differs from requested manifest ID")
    if check_saved:
        _check_saved_manifest(saved, manifest)
    return Capture(plan_path.parent, plan, manifest, verified.qualification, check_saved, inventory)


def source_changes(baseline: Capture, candidate: Capture) -> list[dict]:
    """Show only changed relative names, content hashes, lengths and executable modes."""
    before, after = baseline.inventory, candidate.inventory
    return [
        {
            "path": path,
            "change": (
                "added" if path not in before else "removed" if path not in after else "modified"
            ),
            "baseline": before.get(path),
            "candidate": after.get(path),
        }
        for path in sorted(before.keys() | after.keys())
        if before.get(path) != after.get(path)
    ]


def _summary(capture: Capture) -> dict:
    qualification = capture.qualification
    first = qualification["suite"]["report"]["cases"][0]["report"]
    campaign = qualification["campaign"]
    failure = campaign["failure"]
    relative = f"runs/{capture.failed_run or 'run-1'}/qualification"
    return {
        "qualification_file": f"{relative}/qualification.json",
        "reproducer": (
            {
                "file": f"{relative}/reduced.jsonl",
                "events": failure["minimized_event_count"],
                "sha256": failure["minimized_trace_sha256"],
                "failure_id": failure["failure_id"],
                "failure_class": failure["failure_class"],
            }
            if failure
            else None
        ),
        "generated_traces": campaign["completed_traces"],
        "compared_events": campaign["semantic_coverage"]["compared_events"],
        "status": "verified" if capture.manifest else "recorded-failure",
        "failed_run": capture.failed_run,
        "plan_id": capture.plan["plan_id"],
        "manifest_id": capture.manifest["manifest_id"] if capture.manifest else None,
        "saved_manifest_checked": capture.saved,
        "candidate": qualification["candidate_engine"],
        "reference_version": first["reference_engine"]["version"],
        "qualification_id": qualification["qualification_id"],
        "campaign_id": qualification["campaign"]["campaign_id"],
        "suite_hash": qualification["suite"]["suite_hash"],
    }


def _observed(report: dict | None) -> dict:
    if report is None:
        return {"status": "not-run", "compared_events": 0, "divergence": None}
    status = "matched"
    drift = report["divergence"]
    if drift is not None:
        # A failed snapshot or adapter shutdown takes precedence over the
        # semantic symptom that preceded it, as it does for qualification.
        code = exit_code_for_artifact(
            {
                "artifact_type": "tracebook.conformance.report",
                "divergence": drift,
            }
        )
        status = "operational-error" if code == OPERATIONAL_FAILURE else "drift"
    return {"status": status, "compared_events": report["compared_events"], "divergence": drift}


def _comparison(left: dict | None, right: dict | None) -> dict:
    before, after = _observed(left), _observed(right)
    statuses = before["status"], after["status"]
    if "not-run" in statuses:
        transition = "not-compared"
    elif "operational-error" in statuses:
        transition = "operational-error"
    elif statuses == ("matched", "matched"):
        transition = "both-matched"
    elif statuses == ("matched", "drift"):
        transition = "new-drift"
    elif statuses == ("drift", "matched"):
        transition = "drift-no-longer-observed"
    elif first_difference(before["divergence"], after["divergence"]) is None:
        transition = "same-drift"
    else:
        transition = "changed-drift"
    return {"baseline": before, "candidate": after, "transition": transition}


def _fixed_comparisons(left: dict, right: dict) -> list[dict]:
    rows = []
    for old, new in zip(left["suite"]["report"]["cases"], right["suite"]["report"]["cases"]):
        report = old["report"]
        rows.append(
            {
                "name": old["name"],
                "tags": old["tags"],
                "trace_sha256": report["trace"]["sha256"],
                "event_count": report["trace"]["event_count"],
                "config": report["config"],
                **_comparison(report, new["report"]),
            }
        )
    return rows


def _generated_comparisons(baseline: dict, candidate: dict) -> list[dict]:
    """Index the whole requested workload, preserving missing observations on either side."""
    left = {trace["index"]: trace for trace in baseline["traces"]}
    right = {trace["index"]: trace for trace in candidate["traces"]}
    rows = []
    for expected in _reference_workload()["campaign"]["traces"]:
        index = expected["index"]
        comparison = _comparison(left.get(index), right.get(index))
        rows.append(
            {
                "index": index,
                "seed": expected["seed"],
                "trace_sha256": expected["trace_sha256"],
                "event_count": expected["event_count"],
                **comparison,
            }
        )
    return rows


def _coverage(rows: list[dict], before: dict, after: dict) -> dict:
    left = before["semantic_coverage"]
    right = after["semantic_coverage"]
    shared = sum(
        min(row["baseline"]["compared_events"], row["candidate"]["compared_events"]) for row in rows
    )
    return {
        "basis": left["basis"],
        "shared_events": shared,
        "same_prefix": shared == left["compared_events"] == right["compared_events"],
        "capabilities": [
            {
                "name": name,
                "baseline": left["evidence"][name],
                "candidate": right["evidence"][name],
            }
            for name in left["expected_capabilities"]
        ],
    }


def compare_captures(baseline: Capture, candidate: Capture) -> dict:
    """Separate source and identity changes from observed workload differences."""
    if baseline.root.samefile(candidate.root):
        raise ConformanceError("baseline and candidate must use distinct evidence workspaces")
    left, right = _summary(baseline), _summary(candidate)
    before, after = left["candidate"], right["candidate"]
    if before["name"] != after["name"]:
        raise ConformanceError("candidate names differ between captures")
    if left["campaign_id"] != right["campaign_id"] or left["suite_hash"] != right["suite_hash"]:
        raise ConformanceError("captures do not describe the same workload")
    fields = [name for name in sorted(before) if before[name] != after[name]]
    warnings = []
    if "revision" not in fields and "snapshot_id" in fields:
        warnings.append("The same revision label has different source snapshots.")
    if "revision" in fields and "snapshot_id" not in fields:
        warnings.append("Both revisions have identical captured source.")
    if left["reference_version"] != right["reference_version"]:
        warnings.append("The captures used different reference versions.")
    before_campaign = baseline.qualification["campaign"]
    after_campaign = candidate.qualification["campaign"]
    generated = _generated_comparisons(before_campaign, after_campaign)
    coverage = _coverage(generated, before_campaign, after_campaign)
    if not coverage["same_prefix"]:
        warnings.append("Coverage counts describe different lengths of the same workload.")
    code = max(exit_code_for_artifact(c.qualification) for c in (baseline, candidate))
    if code:
        warnings.append("Stopped runs provide recorded diagnostics only. The pair did not verify.")
    return {
        "schema_version": 1,
        "exit_code": code,
        "both_verified": code == 0,
        "generated_traces": generated,
        "coverage": coverage,
        "fixed_cases": _fixed_comparisons(baseline.qualification, candidate.qualification),
        "artifact_type": "tracebook.conformance.evidence-diff",
        "baseline": left,
        "candidate": right,
        "changed_identity_fields": fields,
        "source_changes": source_changes(baseline, candidate),
        "workload": baseline.plan["qualification"],
        "warnings": warnings,
    }


def register_subcommand(subparsers) -> None:
    command = subparsers.add_parser(
        "evidence-diff",
        help="Recheck two pinned qualification captures and compare source, cases and traces.",
        description=(
            "Check both captures against the bundled reference without launching either "
            "candidate. A stopped pair can supply recorded failure diagnostics only."
        ),
    )
    for side in ("baseline", "candidate"):
        command.add_argument(side, type=Path, help=f"{side} workspace, plan or saved manifest")
        command.add_argument(f"--{side}-revision", required=True, help=f"expected {side} revision")
        command.add_argument(f"--{side}-snapshot", help=f"independent {side} source SHA-256 ID")
        command.add_argument(
            f"--{side}-manifest-id", help=f"independent {side} manifest SHA-256 ID"
        )
    command.add_argument(
        "--output", type=Path, help="Publish comparison JSON to a new file outside both workspaces."
    )
    command.add_argument("--json", action="store_true", help="Print a machine-readable report.")


def _compare_inputs(args: argparse.Namespace) -> dict:
    captures = {}
    errors = {}
    for side in ("baseline", "candidate"):
        try:
            captures[side] = load_capture(
                getattr(args, side),
                revision=getattr(args, f"{side}_revision"),
                snapshot=getattr(args, f"{side}_snapshot"),
                manifest_id=getattr(args, f"{side}_manifest_id"),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            errors[side] = str(exc)
    if not errors:
        try:
            report = compare_captures(captures["baseline"], captures["candidate"])
            report["pins"] = {
                side: {
                    key: getattr(args, f"{side}_{key}")
                    for key in ("revision", "snapshot", "manifest_id")
                    if getattr(args, f"{side}_{key}") is not None
                }
                for side in ("baseline", "candidate")
            }
            report["diff_id"] = _content_id(report)
            return report
        except (OSError, ConformanceError) as exc:
            errors["comparison"] = str(exc)
    return {
        "artifact_type": "tracebook.conformance.evidence-diff",
        "schema_version": 1,
        "exit_code": OPERATIONAL_FAILURE,
        "both_verified": False,
        "errors": errors,
        **{
            side: _summary(captures[side]) if side in captures else {"status": "rejected"}
            for side in ("baseline", "candidate")
        },
    }


def _display(value: object) -> str:
    """Keep captured paths, engine labels and adapter messages on one terminal line."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _detail_lines(row: dict) -> list[str]:
    lines = []
    for side in ("baseline", "candidate"):
        drift = row[side]["divergence"]
        if drift is None:
            continue
        lines.append(
            f"    {side} event {drift['event_index']}  {drift['category']}  "
            f"{_display(drift['path'])}"
        )
        if row[side]["status"] == "operational-error":
            error = drift.get("close_error") or drift.get("snapshot_error") or drift["message"]
            lines.append(f"    {_display(error)[:240]}")
        else:
            lines.append(
                f"    reference {_display(drift['reference'])[:120]}  "
                f"observed {_display(drift['candidate'])[:120]}"
            )
    return lines


def render_summary(report: dict) -> str:
    """Render observed transitions with enough location information for follow-up."""
    lines = []
    if "errors" in report:
        return "\n".join(
            f"{side} verification failed  {_display(message)}"
            for side, message in report["errors"].items()
        )
    lines.append(f"Qualification evidence for {_display(report['baseline']['candidate']['name'])}")
    for side in ("baseline", "candidate"):
        result = report[side]
        status = "verified from plan"
        if result["saved_manifest_checked"]:
            status = "verified with saved manifest"
        if result["failed_run"]:
            status = f"unverified failure in {result['failed_run']}"
        lines.append(f"{side.title():<10} {_display(result['candidate']['revision'])}  {status}")
        lines.append(f"           {result['candidate']['snapshot_id']}")
    changes = report["source_changes"]
    lines.append(f"Changed source entries  {len(changes)}")
    for entry in changes[:8]:
        lines.append(f"  {entry['change']:<9} {_display(entry['path'])}")
    if len(changes) > 8:
        lines.append(f"  See --json for {len(changes) - 8} more entries.")
    for field in ("version", "language"):
        if field in report["changed_identity_fields"]:
            old = _display(report["baseline"]["candidate"][field])
            new = _display(report["candidate"]["candidate"][field])
            lines.append(f"Engine {field}  {old} -> {new}")
    lines.append(f"Fixed cases  {report['workload']['suite_id']}")
    for case in report["fixed_cases"]:
        transition = case["transition"].replace("-", " ")
        lines.append(f"  {case['name']:<20} {transition}")
        lines.extend(_detail_lines(case))
    traces = report["generated_traces"]
    matched = sum(row["transition"] == "both-matched" for row in traces)
    missing = sum(row["transition"] == "not-compared" for row in traces)
    lines.append(f"Generated traces  {matched}/{len(traces)} both matched  {missing} not compared")
    for row in traces:
        if row["transition"] in ("both-matched", "not-compared"):
            continue
        lines.append(
            f"  Trace {row['index']}  seed {row['seed']}  {row['transition'].replace('-', ' ')}"
        )
        lines.extend(_detail_lines(row))
    coverage = report["coverage"]
    lines.append(f"Shared generated events  {coverage['shared_events']}")
    for side in ("baseline", "candidate"):
        result = report[side]
        counts = coverage["capabilities"]
        covered = sum(item[side] > 0 for item in counts)
        events = result["compared_events"]
        unit = "event" if events == 1 else "events"
        lines.append(f"  {side}  {events} {unit}  {covered}/{len(counts)} capabilities")
        if result["reproducer"]:
            lines.append(f"  Reduced {side} trace  {result['reproducer']['file']}")
        elif result["failed_run"]:
            lines.append(f"  Recorded {side} failure  {result['qualification_file']}")
    lines.extend(report["warnings"])
    return "\n".join(lines)


def _output_path(args: argparse.Namespace) -> Path | None:
    if args.output is None:
        return None
    path = args.output.expanduser()
    if path.is_symlink() or path.exists():
        raise ConformanceError(f"evidence diff output already exists: {path}")
    try:
        destination = path.resolve()
        for source in (args.baseline, args.candidate):
            path = source.expanduser()
            root = (path if path.is_dir() else path.parent).resolve()
            # Check filesystem identity as well as spelling on case-insensitive volumes.
            if (
                destination == root
                or root in destination.parents
                or (
                    root.exists()
                    and any(
                        parent.exists() and parent.samefile(root) for parent in destination.parents
                    )
                )
            ):
                raise ConformanceError("evidence diff output must be outside both capture roots")
    except RuntimeError as exc:
        raise ConformanceError("could not resolve evidence paths") from exc
    return destination


def handle_command(args: argparse.Namespace) -> int:
    destination = _output_path(args)
    report = _compare_inputs(args)
    encoded = json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if destination is not None and "errors" not in report:
        _publish_evidence_file(destination, encoded.encode("utf-8"))
    if args.json:
        print(encoded, end="")
    else:
        print(render_summary(report), file=sys.stderr if "errors" in report else sys.stdout)
        if destination is not None and "errors" not in report:
            print(f"Comparison written to {_display(str(destination))}")
    return int(report["exit_code"])
