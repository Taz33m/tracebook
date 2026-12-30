"""Diagnostic runs have isolated engine processes and never certify a profile."""

from __future__ import annotations

from pathlib import Path

from ..conformance.compare import run_conformance
from ..conformance.protocol import AdapterFactory
from .checks import cases


def diagnose(root: Path, factory: AdapterFactory) -> dict:
    checks = cases()
    for case in checks:
        file = root / case.path
        if not file.is_file() or file.read_bytes() != case.encode():
            raise ValueError(f"missing or edited fixture {file}, regenerate in a fresh directory")
    rows = []
    for case in checks:
        row: dict = dict(name=case.name, expectation=case.expectation)
        try:
            report = run_conformance(case.events, factory)
        except (ValueError, OSError, RuntimeError) as exc:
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
        rows.append(row)
    return dict(
        artifact_type="tracebook.starter.diagnosis",
        schema_version=1,
        checks=rows,
        passed=sum(r["status"] == "pass" for r in rows),
        errors=sum(r["status"] == "error" for r in rows),
    )
