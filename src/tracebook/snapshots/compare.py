"""Compare the observable part of two snapshots and name what went unchecked."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from .model import Key, Row, Snapshot
from .numbers import display


def _priority(key: Key) -> tuple:
    symbol, side, price = key
    return symbol, side == "ask", -price if side == "bid" else price


def _side(rows: tuple[Row, ...], ids: bool) -> dict:
    result: dict = {"quantity": display(sum(r.quantity for r in rows))}
    if ids:
        result["orders"] = len(rows)
    return result


def _explain(left: tuple[Row, ...], right: tuple[Row, ...], owners: bool) -> dict:
    expected = {r.order_id: r for r in left}
    actual = {r.order_id: r for r in right}
    queue_a = [i for i in expected if i in actual]
    queue_b = [i for i in actual if i in expected]
    moved = next(
        (
            dict(position=index, expected=a, actual=b)
            for index, (a, b) in enumerate(zip(queue_a, queue_b), 1)
            if a != b
        ),
        None,
    )
    return dict(
        missing=[r.order_id for r in left if r.order_id not in actual],
        unexpected=[r.order_id for r in right if r.order_id not in expected],
        resized=[
            dict(
                order_id=i,
                expected=display(expected[i].quantity),
                actual=display(actual[i].quantity),
            )
            for i in queue_a
            if expected[i].quantity != actual[i].quantity
        ],
        first_shared_priority_change=moved,
        reassigned=[
            dict(order_id=i, expected=expected[i].owner, actual=actual[i].owner)
            for i in queue_a
            if owners and expected[i].owner != actual[i].owner
        ],
    )


def _top(snapshot: Snapshot, limit: int) -> Snapshot:
    # Select complete price levels independently on each side of each market.
    # Keep all orders at the cutoff price in their original queue positions.
    counts: Counter[tuple[str, str]] = Counter()
    levels = {}
    for key in sorted(snapshot.levels, key=_priority):
        market_side = (key[0], key[1])
        counts[market_side] += 1
        if counts[market_side] <= limit:
            levels[key] = snapshot.levels[key]
    return replace(snapshot, levels=levels)


def compare(
    expected: Snapshot,
    actual: Snapshot,
    *,
    depth_only: bool = False,
    levels_per_side: int | None = None,
) -> dict:
    if expected.checkpoint is not None and actual.checkpoint is not None:
        if expected.checkpoint != actual.checkpoint:
            raise ValueError(
                f"different event checkpoints: expected {expected.checkpoint}, "
                f"actual {actual.checkpoint}"
            )
    scope = None
    if levels_per_side is not None:
        if type(levels_per_side) is not int or levels_per_side < 1:
            raise ValueError("--levels-per-side must be a positive integer")
        left_count, right_count = len(expected.levels), len(actual.levels)
        expected, actual = _top(expected, levels_per_side), _top(actual, levels_per_side)
        scope = dict(
            levels_per_side=levels_per_side,
            expected_omitted_levels=left_count - len(expected.levels),
            actual_omitted_levels=right_count - len(actual.levels),
        )
    known = {s.has_ids for s in (expected, actual) if s.has_ids is not None}
    if len(known) > 1 and not depth_only:
        raise ValueError("only one export has order IDs, request --depth-only to compare totals")
    ids = not depth_only and True in known
    owners = ids and expected.owners is True and actual.owners is True
    changes = []
    shared_orders = priority_queues = 0
    keys = expected.levels.keys() | actual.levels.keys()
    for key in sorted(keys, key=_priority):
        left = expected.levels.get(key, ())
        right = actual.levels.get(key, ())
        if ids and left == right:
            shared_orders += len(left)
            priority_queues += int(len(left) >= 2)
            continue
        before, after = _side(left, ids), _side(right, ids)
        if ids:
            # IDs at different prices are additions/removals, not evidence of
            # owner or relative queue equality at this price.
            here = {order.order_id for order in left}
            shared = sum(order.order_id in here for order in right)
            shared_orders += shared
            priority_queues += int(shared >= 2)
        if before == after and (
            not ids
            or (
                not owners
                and all(
                    (a.order_id, a.quantity) == (b.order_id, b.quantity)
                    for a, b in zip(left, right, strict=True)
                )
            )
        ):
            continue
        symbol, side, price = key
        diff: dict = dict(
            symbol=symbol, side=side, price=display(price), expected=before, actual=after
        )
        if ids:
            diff["queue"] = _explain(left, right, owners)
        changes.append(diff)
    ownership_compared = owners and shared_orders > 0
    report: dict = dict(
        artifact_type="tracebook.snapshot.diff",
        schema_version=1,
        checked=["depth"]
        + (["orders"] if ids else [])
        + (["priority"] if priority_queues else [])
        + (["owners"] if ownership_compared else []),
        unchecked=([] if ids else ["orders"])
        + ([] if priority_queues else ["priority"])
        + ([] if ownership_compared else ["owners"])
        + ["fills", "outcomes", "intermediate_state"],
        levels=len(keys),
        differences=changes,
        missing_symbols=sorted(expected.symbols - actual.symbols),
        unexpected_symbols=sorted(actual.symbols - expected.symbols),
        matches=not changes and expected.symbols == actual.symbols,
    )
    if ids:
        report["order_coverage"] = dict(
            expected=sum(map(len, expected.levels.values())),
            actual=sum(map(len, actual.levels.values())),
            shared_at_level=shared_orders,
            shared_priority_queues=priority_queues,
            owners_compared=shared_orders if owners else 0,
        )
    if scope is not None:
        report["scope"] = scope
        report["unchecked"].append("deeper_levels")
    if expected.checkpoint is not None or actual.checkpoint is not None:
        report["checkpoint"] = dict(expected=expected.checkpoint, actual=actual.checkpoint)
        coverage = "checked" if expected.checkpoint == actual.checkpoint else "unchecked"
        report[coverage].append("checkpoint")
    return report
