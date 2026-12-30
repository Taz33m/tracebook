"""Optional execution evidence supplied separately from the final book."""

from __future__ import annotations

from pathlib import Path

from ..conformance.model import Outcome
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


def _outcome(item: dict, loc: str) -> dict:
    try:
        if not isinstance(item.get("status"), str):
            raise ValueError("expected a status string")
        result = Outcome.from_dict(item)
    except ValueError as exc:
        raise ValueError(f"{loc}: {exc}") from exc
    return dict(status=result.status, reason=result.reason)


def _load(path: Path, kind: str, symbol: str | None) -> list[dict]:
    try:
        items = decode(path.read_text(encoding="utf-8-sig"))
        if not isinstance(items, list):
            raise ValueError(f"expected an array of {kind}")
        rows = []
        for num, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"[{num}]: expected an object")
            parse = _fill if kind == "fills" else _outcome
            parsed = parse(item, f"[{num}]")
            if kind == "fills" and symbol is not None and parsed["symbol"] != symbol:
                raise ValueError(f"[{num}].symbol: expected --symbol {symbol!r}")
            rows.append(parsed)
        return rows
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def with_log(
    report: dict, kind: str, expected: Path, actual: Path, *, symbol: str | None = None
) -> dict:
    if kind not in ("fills", "outcomes"):
        raise ValueError("expected fills or outcomes")
    left, right = _load(expected, kind, symbol), _load(actual, kind, symbol)
    for side, path, rows in (("expected", expected, left), ("actual", actual, right)):
        stop = report.get("checkpoint", {}).get(side)
        if stop is None:
            continue
        if kind == "outcomes" and len(rows) != stop:
            raise ValueError(
                f"{path}: {len(rows)} outcomes for {side} snapshot at event {stop}, expected {stop}"
            )
        if kind == "fills" and stop == 0 and rows:
            raise ValueError(f"{path}: the initial {side} checkpoint cannot have fills")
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
        checked=[*report["checked"], kind],
        unchecked=[key for key in report["unchecked"] if key != kind],
        **{kind: dict(expected=len(left), actual=len(right), first_difference=change)},
    )
