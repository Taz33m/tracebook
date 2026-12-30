"""Run independent measurements and keep operational failures visible."""

from __future__ import annotations

from ...conformance.model import ConformanceConfig, EngineMetadata
from ...conformance.protocol import AdapterFactory
from ._cases import DEFAULT, plan
from ._measure import IdentityChange, measure
from ._sample import timed_out
from ._trace import prefix


def probe(factory: AdapterFactory, *, levels: int = DEFAULT, orders: int = DEFAULT) -> dict:
    """Probe both queues. Stop scheduling fresh engines after any operational error."""
    cases = plan(levels, orders)
    checks: list[dict] = []
    first = None
    engine: EngineMetadata | None = None
    for case in cases:
        try:
            row, current = measure(case, factory, engine)
        except Exception as error:
            reason = "timeout" if timed_out(error) else "start_error"
            if isinstance(error, IdentityChange):
                reason = "identity_changed"
            checks.append(
                dict(
                    name=case.name,
                    side=case.queue,
                    dimension=case.dimension,
                    requested=case.limit,
                    status="error",
                    phase="start",
                    reason=reason,
                    error=str(error),
                    attempted=0,
                    last_pass=None,
                    first_failure=None,
                    observed=None,
                    divergence=None,
                )
            )
            break
        checks.append(row)
        if first is None and row["status"] != "pass":
            first = prefix(case, row)
        if engine is None:
            engine = current
        if row["status"] == "error":
            break

    return dict(
        artifact_type="tracebook.adapter.depth",
        schema_version=1,
        snapshot_policy="after_each_accepted_insert",
        config=ConformanceConfig().to_dict(),
        engine=engine.to_dict() if engine is not None else None,
        limits=dict(levels=levels, orders=orders),
        checks=checks,
        first_failure=first,
        skipped=[case.name for case in cases[len(checks) :]],
        passed=sum(row["status"] == "pass" for row in checks),
        different=sum(row["status"] == "different" for row in checks),
        errors=sum(row["status"] == "error" for row in checks),
    )
