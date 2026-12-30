"""Compare the observable part of two snapshots and name what went unchecked."""

from __future__ import annotations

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


def compare(expected: Snapshot, actual: Snapshot, *, depth_only: bool = False) -> dict:
    known = {s.has_ids for s in (expected, actual) if s.has_ids is not None}
    if len(known) > 1 and not depth_only:
        raise ValueError("only one export has order IDs, request --depth-only to compare totals")
    ids = not depth_only and True in known
    owners = ids and expected.owners is True and actual.owners is True
    changes = []
    keys = expected.levels.keys() | actual.levels.keys()
    for key in sorted(keys, key=_priority):
        left = expected.levels.get(key, ())
        right = actual.levels.get(key, ())
        before, after = _side(left, ids), _side(right, ids)
        if before == after and (
            not ids
            or left == right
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
    return dict(
        artifact_type="tracebook.snapshot.diff",
        schema_version=1,
        checked=["depth"]
        + (["orders", "priority"] if ids else [])
        + (["owners"] if owners else []),
        unchecked=([] if ids else ["orders", "priority"])
        + ([] if owners else ["owners"])
        + ["fills", "outcomes", "intermediate_state"],
        levels=len(keys),
        differences=changes,
        missing_symbols=sorted(expected.symbols - actual.symbols),
        unexpected_symbols=sorted(actual.symbols - expected.symbols),
        matches=not changes and expected.symbols == actual.symbols,
    )
