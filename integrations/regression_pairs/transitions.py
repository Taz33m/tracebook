"""Exercise four pinned before/after pairs across a fixed, synthetic queue grid."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from benchmark import order, stream

from tracebook.conformance.external import ExternalProcessAdapterFactory
from tracebook.conformance.model import ConformanceConfig, trace_sha256
from tracebook.conformance.revisions import RevisionCase, compare_revisions

HERE = Path(__file__).resolve().parent


def cases(family):
    """Only the Rust pairs implement IOC and FOK in this experiment."""
    kinds = ["LIMIT"] if family == "go" else ["LIMIT", "IOC", "FOK"]
    for owners, prices, qty, policy, kind in itertools.product(
        [(1, 2, 1), (2, 1, 3), (2, 3, 1), (1, 1, 2)],
        [(99, 100, 100), (100, 100, 100), (99, 99, 100)],
        [3, 5, 6, 10, 14, 15, 18, 19],
        ["CANCEL_INCOMING", "CANCEL_RESTING"],
        kinds,
    ):
        orders = [order(i + 1, size, owners[i], prices[i]) for i, size in enumerate((5, 9, 4))]
        orders.append(order(4, qty, 1, 100, "BUY", kind))
        config = ConformanceConfig.from_dict(
            dict(
                matching_algorithm="pro_rata" if family == "go" else "fifo",
                self_trade_policy=policy,
            )
        )
        name = f"owners={owners} prices={prices} qty={qty} policy={policy} kind={kind}"
        yield RevisionCase(name, stream(orders, False, 1), config)


def measure(family, binaries, before, after):
    report = compare_revisions(
        cases(family),
        ExternalProcessAdapterFactory([str(binaries / before)]),
        ExternalProcessAdapterFactory([str(binaries / after)]),
        baseline_version=before,
        candidate_version=after,
    )
    if report.exit_code == 2:
        raise RuntimeError(f"unmeasured case for {after}")
    digest = hashlib.sha256()
    changes = []
    for pair in report.cases:
        row = dict(
            config=pair.case.config.to_dict(),
            trace=trace_sha256(pair.case.events),
            status=pair.status,
            baseline=pair.baseline.symptom(),
            candidate=pair.candidate.symptom(),
        )
        digest.update((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
        if pair.status == "changed_failure":
            changes.append(
                dict(
                    case=pair.case.name,
                    baseline=pair.baseline.report.divergence.path,
                    candidate=pair.candidate.report.divergence.path,
                )
            )
    return dict(
        before=before,
        after=after,
        cases=len(report.cases),
        counts=report.to_dict()["counts"],
        changes=changes,
        evidence_sha256=digest.hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    args = parser.parse_args()
    results = []
    for line in (HERE / "revisions.txt").read_text().splitlines():
        family, repository, before, after = line.split()
        data = measure(family, args.binaries.resolve(), before, after)
        results.append(dict(repository=repository, **data))
    print(json.dumps(results, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
