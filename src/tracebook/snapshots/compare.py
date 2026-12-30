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


def compare(expected: Snapshot, actual: Snapshot, *, depth_only: bool = False) -> dict:
    known = {s.has_ids for s in (expected, actual) if s.has_ids is not None}
    if len(known) > 1 and not depth_only:
        raise ValueError("only one export has order IDs, request --depth-only to compare totals")
    ids = not depth_only and True in known
    changes = []
    keys = expected.levels.keys() | actual.levels.keys()
    for key in sorted(keys, key=_priority):
        left = expected.levels.get(key, ())
        right = actual.levels.get(key, ())
        before, after = _side(left, ids), _side(right, ids)
        if before == after and (not ids or left == right):
            continue
        symbol, side, price = key
        changes.append(
            dict(symbol=symbol, side=side, price=display(price), expected=before, actual=after)
        )
    return dict(
        artifact_type="tracebook.snapshot.diff",
        schema_version=1,
        checked=["depth"] + (["orders", "priority"] if ids else []),
        unchecked=([] if ids else ["orders", "priority"])
        + ["fills", "outcomes", "intermediate_state"],
        levels=len(keys),
        differences=changes,
        matches=not changes,
    )
