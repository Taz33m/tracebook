"""Optional execution evidence supplied separately from the final book."""

from __future__ import annotations

from pathlib import Path

from .model import identifier, label
from .numbers import display, units
from .read import decode, _required


def _fill(item: dict, loc: str) -> dict:
    result = dict(symbol=label(_required(item, "symbol", loc), loc + ".symbol"))
    for key in ("buy_order_id", "sell_order_id"):
        result[key] = identifier(_required(item, key, loc), loc + "." + key)
    for key in ("price", "quantity"):
        result[key] = display(units(_required(item, key, loc), loc + "." + key))
    return result


def _load(path: Path) -> list[dict]:
    try:
        items = decode(path.read_text(encoding="utf-8-sig"))
        if not isinstance(items, list):
            raise ValueError("expected an array of fills")
        rows = []
        for num, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"[{num}]: expected an object")
            rows.append(_fill(item, f"[{num}]"))
        return rows
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def with_fills(report: dict, expected: Path, actual: Path) -> dict:
    left, right = _load(expected), _load(actual)
    change = None
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        if a != b:
            change = dict(position=index + 1, expected=a, actual=b)
            break
    return dict(
        report,
        matches=report["matches"] and change is None,
        checked=[*report["checked"], "fills"],
        unchecked=[key for key in report["unchecked"] if key != "fills"],
        fills=dict(expected=len(left), actual=len(right), first_difference=change),
    )
