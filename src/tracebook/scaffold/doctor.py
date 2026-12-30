"""Diagnostic runs have isolated engine processes and never certify a profile."""

from __future__ import annotations

from pathlib import Path

from ..conformance.compare import run_conformance
from ..conformance.protocol import AdapterFactory
from .checks import Check, cases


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
        "Generate a scaffold in a fresh directory. Preserve custom traces separately "
        "and copy the listed original checks into this project. Keep your engine binding."
    )
    raise ValueError("\n".join(parts))


def diagnose(root: Path, factory: AdapterFactory, *, only: tuple[str, ...] = ()) -> dict:
    checks = tuple(c for c in cases() if not only or c.name in only)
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
    return dict(
        artifact_type="tracebook.starter.diagnosis",
        schema_version=1,
        engine=identity.to_dict() if identity else None,
        checks=rows,
        skipped=[case.name for case in cases() if case not in checks],
        passed=sum(r["status"] == "pass" for r in rows),
        different=sum(r["status"] == "different" for r in rows),
        errors=sum(r["status"] == "error" for r in rows),
    )


def _error_key(row: dict) -> tuple:
    if "error" in row:
        return ("launch", row["error"])
    diff = row["divergence"]
    return tuple(
        diff.get(key) for key in ("event_index", "path", "message", "snapshot_error", "close_error")
    )


def render(report: dict) -> str:
    lines = []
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
                lines.append(f"  {fixture}  (--only {row['name']})")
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
    lines.append(
        f"{report['passed']}/{total} starter checks passed. Profile qualification is separate."
    )
    return "\n".join(lines)


def run(args, factory: AdapterFactory) -> int:
    import json

    report = diagnose(args.project, factory, only=tuple(args.only))
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 2 if report["errors"] else int(report["passed"] != len(report["checks"]))
