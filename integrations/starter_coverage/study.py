"""Evaluate behavioral controls without credit for setup failures or a failing baseline."""

from __future__ import annotations

from functools import partial

from tracebook.conformance import run_conformance
from tracebook.conformance.model import ConformanceConfig, EngineMetadata
from tracebook.conformance.protocol import AdapterFactory, EngineAdapter
from tracebook.scaffold.checks import Check

from .controls import BINDING, CLEAN, EXCLUDED, RUNTIME, Control

_EXPECTED_ERRORS = {
    "duplicate-resting-row": "duplicate order id",
    "rejection-with-fill": "rejected command reported executions",
}


def _score(controls: tuple[str, ...], detected: dict) -> dict:
    return {
        "total": len(controls),
        "detected": [key for key in controls if detected[key]],
        "escaped": [key for key in controls if not detected[key]],
    }


def measure(checks: tuple[Check, ...], factory: AdapterFactory) -> dict:
    """Start a new session per case and mutation. Abort on uncontrolled errors."""
    if not checks or len({c.name for c in checks}) != len(checks):
        raise ValueError("supply nonempty, distinct cases")
    identity: EngineMetadata | None = None

    def consistent(config: ConformanceConfig) -> EngineAdapter:
        nonlocal identity
        peer = factory(config)
        if identity is not None and peer.metadata != identity:
            peer.close()
            raise ValueError("engine identity changed")
        identity = peer.metadata
        return peer

    for case in checks:
        for baseline in (consistent, partial(Control, factory=consistent, fault=CLEAN)):
            report = run_conformance(case.events, baseline)
            if not report.conformant:
                raise ValueError(f"unclean baseline for {case.name}: {report.divergence}")

    evidence: dict[str, dict] = {}
    for fault in (*BINDING, *RUNTIME, *EXCLUDED):
        evidence[fault] = {}
        candidate = partial(Control, factory=consistent, fault=fault)
        for case in checks:
            report = run_conformance(case.events, candidate)
            change = report.divergence
            if change is None:
                continue
            if fault in RUNTIME:
                if not report.operational_failure or _EXPECTED_ERRORS[fault] not in change.message:
                    raise ValueError(f"unexpected runtime result in {case.name}/{fault}: {change}")
            elif report.operational_failure or fault in EXCLUDED:
                raise ValueError(f"unexpected result in {case.name}/{fault}: {change}")
            evidence[fault][case.name] = dict(
                event=change.event_index, path=change.path, category=change.category
            )
    if identity is None:
        raise ValueError("no baseline engine")
    return dict(
        engine=identity.to_dict(),
        cases=[c.name for c in checks],
        binding=_score(BINDING, evidence),
        runtime=_score(RUNTIME, evidence),
        excluded=list(EXCLUDED),
        evidence=evidence,
    )
