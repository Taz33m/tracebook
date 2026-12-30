"""Replay historical revisions on normalized, synthetic order streams."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tracebook.conformance import ConformanceConfig
from tracebook.conformance.compare import run_conformance
from tracebook.conformance.external import ExternalProcessAdapterFactory
from tracebook.conformance.minimize import minimize_failing_trace
from tracebook.events import MarketEvent

HERE = Path(__file__).resolve().parent


def order(order_id, qty, owner, price=100, side="SELL", kind="LIMIT"):
    return dict(
        op="new",
        symbol="X",
        order_id=order_id,
        side=side,
        order_type=kind,
        owner=owner,
        quantity=qty,
        price=price,
    )


def cases():
    # Revision pairs in revisions.txt. Vary only the event under study, keeping
    # three away-from-touch asks as removable context.
    noise = [order(10, 4, 7, 105), order(11, 6, 8, 104), order(12, 2, 9, 103)]
    foreign, own = order(1, 5, 2), order(2, 9, 1)
    resting, incoming = "CANCEL_RESTING", "CANCEL_INCOMING"
    buy = order(3, 3, 1, side="BUY")
    for policy in ["NONE", incoming, resting]:
        yield 0, "own-liquidity", policy, noise + [own, buy]
    yield 0, "other-owner", "NONE", noise + [foreign, buy]
    yield 0, "uneven-allocation", "NONE", noise + [foreign, own, buy]
    yield 1, "fok-partial", resting, noise + [foreign, own, order(3, 6, 1, 100, "BUY", "FOK")]
    # Deleting the first four events exposes an earlier disagreement shared by
    # both versions. Category-only reduction then drops the triggering FOK.
    yield 1, "fok-masked", resting, noise + [
        order(1, 9, 1, 99),
        order(2, 5, 3),
        order(3, 9, 2),
        order(4, 3, 2, 100, "BUY"),
        order(5, 6, 1, 99, "BUY", "FOK"),
    ]
    yield 2, "residual", incoming, noise + [foreign, own, order(3, 6, 1, side="BUY")]
    yield 3, "unreachable", incoming, noise + [foreign, own, buy]
    yield 3, "maker-policy", resting, noise + [foreign, own, buy]


def stream(orders, mirror, scale):
    result = []
    for item in orders:
        event = dict(item, quantity=item["quantity"] * scale)
        if mirror:
            event["side"] = "SELL" if item["side"] == "BUY" else "BUY"
            event["price"] = 200 - item["price"]
        result.append(MarketEvent.from_mapping(event))
    return tuple(result)


def measure(events, config, binaries, before, after):
    def adapter(revision):
        return ExternalProcessAdapterFactory([str(binaries / revision)])

    def replay(trial, revision):
        result = run_conformance(trial, adapter(revision), config)
        if result.operational_failure or result.candidate_engine.version != revision:
            raise RuntimeError(f"invalid candidate run {revision}: {result.divergence}")
        return "pass" if result.conformant else result.divergence.category

    old, new = replay(events, before), replay(events, after)
    row = dict(before=old, after=new)
    if old == "pass" or new != "pass":
        return row

    def contrast(trial):
        candidate, control = replay(trial, before), replay(trial, after)
        return candidate != "pass" and control == "pass"

    baseline = minimize_failing_trace(events, adapter(before), config)
    paired = minimize_failing_trace(events, adapter(before), config, control_factory=adapter(after))
    if not paired.one_minimal or not contrast(paired.events):
        raise RuntimeError("reduced witness did not replay")
    # Also count deletions that still separate the builds with a different
    # observable (for example, a missing maker instead of an illegal fill).
    survivors = []
    for j in range(len(paired.events)):
        trial = paired.events[:j] + paired.events[j + 1 :]
        category = replay(trial, before)
        control = replay(trial, after)
        if category != "pass" and control == "pass":
            if category == old:
                raise RuntimeError("a deletion still separates with the same category")
            survivors.append(category)
    return dict(
        row,
        baseline_ids=ids(baseline.events),
        baseline_separates=int(contrast(baseline.events)),
        paired_ids=ids(paired.events),
        paired_separates=1,
        deletions=len(paired.events),
        changed_category=" ".join(survivors),
        candidate_runs=paired.runs,
        control_runs=paired.control.runs,
        vetoes=paired.control.rejected,
    )


def ids(events):
    return " ".join(str(e.order_id) for e in events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    parser.add_argument(
        "--traces", type=Path, help="write the normalized JSONL inputs to a new directory"
    )
    args = parser.parse_args()
    if args.traces:
        args.traces.mkdir(parents=True)
    pairs = [line.split() for line in (HERE / "revisions.txt").read_text().splitlines()]
    writer = csv.DictWriter(
        sys.stdout,
        fieldnames=(
            "case revision policy side scale events before after baseline_ids baseline_separates "
            "paired_ids paired_separates deletions changed_category "
            "candidate_runs control_runs vetoes"
        ).split(),
        lineterminator="\n",
    )
    writer.writeheader()
    for pair, name, policy, orders in cases():
        family, _, before, after = pairs[pair]
        config = ConformanceConfig.from_dict(
            {
                "matching_algorithm": "pro_rata" if family == "go" else "fifo",
                "self_trade_policy": policy,
            }
        )
        for mirror in (False, True):
            side = "sell" if mirror else "buy"
            for scale in (1, 2, 5):
                events = stream(orders, mirror, scale)
                if args.traces:
                    trace = args.traces / f"{name}-{policy}-{side}-{scale}.jsonl"
                    trace.write_text("".join(json.dumps(e.to_dict()) + "\n" for e in events))
                writer.writerow(
                    dict(
                        case=name,
                        revision=after[:12],
                        policy=policy,
                        side=side,
                        scale=scale,
                        events=len(events),
                        **measure(events, config, args.binaries.resolve(), before, after),
                    )
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
