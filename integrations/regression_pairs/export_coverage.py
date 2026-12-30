"""Compare snapshots and optional logs against independent observations from pinned builds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from transitions import cases
from tracebook.conformance.external import ExternalProcessAdapterFactory
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.snapshots.compare import compare
from tracebook.snapshots.logs import with_log
from tracebook.snapshots.read import parse_json

HERE = Path(__file__).resolve().parent


def levels(book):
    depth = Counter()
    for market in book.books:
        for side in ("bids", "asks"):
            for order in getattr(market, side):
                depth[market.symbol, side, Decimal(order.price)] += Decimal(
                    order.remaining_quantity
                )
    return depth


def observe(engine, events, folder, label):
    with closing(engine):
        observations = [engine.apply(event, i) for i, event in enumerate(events, 1)]
        book = engine.snapshot()
        final = observations[-1]
        if book.digest() != final.state_hash or book.order_count != final.resting_order_count:
            raise ValueError("inconsistent final book")
    fills = folder / f"{label}.json"
    fills.write_text(json.dumps([f.to_dict() for row in observations for f in row.trades]))
    return observations, book, parse_json(json.dumps(book.to_dict())), fills


def check(reference, candidate):
    a, book_a, snapshot_a, fills_a = reference
    b, book_b, snapshot_b, fills_b = candidate
    pairs = list(zip(a, b, strict=True))
    trade = any(x.trades != y.trades for x, y in pairs)
    status = any(
        (x.outcome.status, x.outcome.reason) != (y.outcome.status, y.outcome.reason)
        for x, y in pairs
    )
    book = any(
        x.state_hash != y.state_hash or x.resting_order_count != y.resting_order_count
        for x, y in pairs
    )
    by_level = compare(snapshot_a, snapshot_b, depth_only=True)
    by_order = compare(snapshot_a, snapshot_b)
    rich = with_log(by_level, "fills", fills_a, fills_b)
    mismatches = dict(
        full=book or trade or status,
        depth=not by_level["matches"],
        orders=not by_order["matches"],
        depth_and_fills=not rich["matches"],
    )
    if mismatches["depth"] != (levels(book_a) != levels(book_b)):
        raise ValueError("price-level check disagrees with independent decimal sum")
    if mismatches["orders"] != (book_a != book_b):
        raise ValueError("order check disagrees with native state")
    if mismatches["depth_and_fills"] != (mismatches["depth"] or trade):
        raise ValueError("fill log check disagrees with per-event matching")
    return mismatches


def measure(root, family, before, after, expected, folder):
    totals = Counter()
    for case in cases(family):
        reference = observe(ReferenceEngineAdapter(case.config), case.events, folder, "ref")
        for revision in (before, after):
            engine = ExternalProcessAdapterFactory([str(root / revision)])(case.config)
            if engine.metadata.version != revision:
                engine.close()
                raise ValueError("adapter revision mismatch")
            candidate = observe(engine, case.events, folder, "actual")
            totals.update(check(reference, candidate))
            totals["runs"] += 1
    counts = expected["counts"]
    failures = (
        counts["fixed"]
        + counts["regression"]
        + 2 * (counts["same_failure"] + counts["changed_failure"])
    )
    if (before, after, totals["runs"], totals["full"]) != (
        expected["before"],
        expected["after"],
        expected["cases"] * 2,
        failures,
    ):
        raise ValueError(f"revision suite drift for {after}")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engines", type=Path)
    root = parser.parse_args().engines.resolve()
    revisions = (HERE / "revisions.txt").read_text().splitlines()
    published = json.loads((HERE / "transitions.json").read_text())
    total = Counter()
    pairs = {}
    with TemporaryDirectory() as tmp:
        for line, expected in zip(revisions, published, strict=True):
            family, _, before, after = line.split()
            counts = measure(root, family, before, after, expected, Path(tmp))
            pairs[after] = dict(counts)
            total.update(counts)
    print(json.dumps(dict(pairs=pairs, total=dict(total)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
