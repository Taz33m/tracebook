"""Diagnostic runs have isolated engine processes and never certify a profile."""

from __future__ import annotations

from pathlib import Path

from ..conformance.compare import run_conformance
from ..conformance.protocol import AdapterFactory
from .checks import Check, cases, extended_names


def _verify(root: Path, checks: tuple[Check, ...]) -> None:
    missing = []
    edited = []
    for case in checks:
        file = root / case.path
        if not file.is_file():
            missing.append(case.path)
        elif file.read_bytes() != case.encode():
            edited.append(case.path)
    if not missing and not edited:
        return
    parts = [f"Starter fixtures in {root} need attention."]
    if missing:
        parts.append("Missing  " + ", ".join(missing))
    if edited:
        parts.append("Edited  " + ", ".join(edited))
    parts.append(
        "Generate a scaffold in a fresh directory. Run doctor on that directory "
        "with your existing --candidate command. This keeps your binding and edited traces intact."
    )
    raise ValueError("\n".join(parts))


def check_names() -> tuple[str, ...]:
    """List all --only choices without materializing optional cases."""
    return tuple(c.name for c in cases()) + extended_names()


def diagnose(
    root: Path, factory: AdapterFactory, *, only: tuple[str, ...] = (), extended: bool = False
) -> dict:
    available = cases(extended=extended)
    if not extended and (extras := set(only).intersection(extended_names())):
        raise ValueError(f"use --extended --only {min(extras)} for optional starter checks")
    checks = tuple(c for c in available if not only or c.name in only)
    if only and len(checks) != len(set(only)):
        raise ValueError("unknown starter check")
    _verify(root, checks)
    identity = None
    rows = []
    for case in checks:
        row: dict = dict(name=case.name, fixture=case.path, expectation=case.expectation)
        try:
            report = run_conformance(case.events, factory)
        except Exception as exc:
            # The factory can raise implementation-specific exceptions at any check.
            row.update(status="error", error=str(exc))
        else:
            status = (
                "pass"
                if report.conformant
                else ("error" if report.operational_failure else "different")
            )
            row.update(
                status=status,
                compared=report.compared_events,
                engine=report.candidate_engine.to_dict(),
                divergence=report.divergence.to_dict() if report.divergence else None,
            )
            if identity is None:
                identity = report.candidate_engine
            elif identity != report.candidate_engine:
                row.update(status="error", error="engine identity changed between starter checks")
        rows.append(row)
    result = dict(
        artifact_type="tracebook.starter.diagnosis",
        schema_version=1,
        engine=identity.to_dict() if identity else None,
        checks=rows,
        skipped=[case.name for case in available if case not in checks],
        passed=sum(r["status"] == "pass" for r in rows),
        different=sum(r["status"] == "different" for r in rows),
        errors=sum(r["status"] == "error" for r in rows),
    )
    if extended:
        result["extended"] = True
    return result


def _error_key(row: dict) -> tuple:
    if "error" in row:
        return ("launch", row["error"])
    diff = row["divergence"]
    return tuple(
        diff.get(key) for key in ("event_index", "path", "message", "snapshot_error", "close_error")
    )


def render(report: dict) -> str:
    lines = []
    selector = "--extended --only" if report.get("extended") else "--only"
    if engine := report.get("engine"):
        lines.append(f"{engine['name']!r}  {engine['version']!r}  {engine['language']!r}")
    groups: dict[tuple, list[str]] = {}
    for row in report["checks"]:
        if row["status"] == "error":
            groups.setdefault(_error_key(row), []).append(row["name"])
    for row in report["checks"]:
        names = [row["name"]]
        if row["status"] == "error":
            names = groups[_error_key(row)]
            if names[0] != row["name"]:
                continue
        lines.append(f"{row['status'].upper():9}  " + ", ".join(names))
        if row["status"] == "pass":
            continue
        if len(names) == 1:
            lines.append("  " + row["expectation"])
            if fixture := row.get("fixture"):
                lines.append(f"  {fixture}  ({selector} {row['name']})")
        else:
            lines.append(f"  {len(names)} checks stopped with the same error.")
        if "error" in row:
            lines.append(f"  {row['error']}")
        elif diff := row.get("divergence"):
            lines.append(f"  Event {diff['event_index']}  {diff['path']}  {diff['message']}")
            if row["status"] == "different":
                lines.append(f"  expected {diff['reference']!r}  observed {diff['candidate']!r}")
            for name in ("snapshot_error", "close_error"):
                if diff.get(name):
                    lines.append("  " + diff[name])
    if report["skipped"]:
        lines.append("Not selected  " + ", ".join(report["skipped"]))
    total = len(report["checks"])
    kind = "extended starter" if report.get("extended") else "starter"
    lines.append(
        f"{report['passed']}/{total} {kind} checks passed. Profile qualification is separate."
    )
    return "\n".join(lines)


def run(args, factory: AdapterFactory) -> int:
    import json

    report = diagnose(
        args.project, factory, only=tuple(args.only), extended=getattr(args, "extended", False)
    )
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 2 if report["errors"] else int(report["passed"] != len(report["checks"]))
