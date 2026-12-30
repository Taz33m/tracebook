"""Summarize native command shapes without retaining individual rows."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from itertools import islice
from typing import Any

from ._binding import numeric_text
from ._fields import (
    CSVCell,
    MAX_FIELDS,
    FieldPath,
    csv_column,
    label,
    lookup,
    pointer,
    split_path,
    walk,
)
from ._input import RecordingError, Source
from ._operations import OPERATIONS
from ._source import CSV_DELIMITERS, commands
from ._time import Clock

MAX_VARIANTS = 128
MAX_VARIANT_FIELDS = 4096
_SELECTORS = {"action", "event", "eventtype", "kind", "msgtype", "op", "operation", "type"}
_NON_COMMANDS = {
    "bid",
    "ask",
    "buy",
    "sell",
    "limit",
    "market",
    "ioc",
    "fok",
    "trade",
    "fill",
    "filled",
    "snapshot",
    "depth",
    "heartbeat",
}
_TYPES = {
    int: "integer",
    Decimal: "number",
    str: "string",
    bool: "boolean",
    list: "array",
    dict: "object",
    type(None): "null",
    CSVCell: "empty",
}


class _Profile:
    def __init__(self) -> None:
        self.rows = 0
        self.fields: dict[str, Counter[str]] = {}
        self.forms: dict[str, Counter[str]] = {}
        self.calendar: Counter[str] = Counter()
        self.offsets: Counter[str] = Counter()

    def add(
        self, items: dict[str, Any], selectors: set[str] | None = None, *, tabular: bool = False
    ) -> int:
        self.rows += 1
        previous = len(self.fields)
        for path, value in items.items():
            if path not in self.fields:
                if len(self.fields) >= MAX_FIELDS:
                    raise RecordingError(f"more than {MAX_FIELDS} distinct field paths")
                self.fields[path] = Counter()
            types = self.fields[path]
            kind = _TYPES[type(value)]
            if selectors is not None and kind in {"string", "integer"} and kind not in types:
                if _name(path) in _SELECTORS:
                    selectors.add(path)
            types[kind] += 1
            if tabular and isinstance(value, str) and (form := numeric_text(value)):
                if path not in self.forms:
                    self.forms[path] = Counter()
                self.forms[path][form] += 1
            elif tabular and isinstance(value, str) and len(value) >= 19 and value[4] == "-":
                try:
                    clock = Clock.parse(value)
                except RecordingError:
                    continue
                self.calendar[path] += 1
                if clock.has_offset:
                    self.offsets[path] += 1
        return len(self.fields) - previous

    def observations(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "fields": {
                path: {
                    "types": dict(sorted(types.items())),
                    **({"calendar_text": self.calendar[path]} if path in self.calendar else {}),
                    "missing": self.rows - sum(types.values()),
                    **(
                        {"numeric_text": dict(sorted(self.forms[path].items()))}
                        if path in self.forms
                        else {}
                    ),
                }
                for path, types in sorted(self.fields.items())
            },
        }


_SIDE_FLAGS = {"isbuy", "issell", "isbid", "isask"}
_CSV_NAMES = {
    "command": "operation",
    "commandtype": "operation",
    "opcode": "op",
    "messagetype": "msgtype",
    "actioncode": "action",
    "market": "symbol",
    "clientid": "clientorderid",
    "remainingquantity": "leavesqty",
    "openqty": "leavesqty",
    "orderquantity": "quantity",
    "orderqty": "qty",
}


def _name(path: str, tabular: bool = False) -> str:
    key = split_path(path)[-1].lower().replace("_", "").replace("-", "")
    if tabular:
        compact = key.replace(" ", "")
        return _CSV_NAMES.get(compact, compact)
    return key


_ACTIONS = {**{op: op for op in OPERATIONS}, "add": "new", "submit": "new", "place": "new"}
_NAMES = {
    "symbol": {"symbol", "instrument", "pair", "sym"},
    "order_id": {
        "id",
        "orderid",
        "clientorderid",
        "clordid",
        "oid",
        "orderuuid",
        "clientorderuuid",
    },
    "side": {"side", "direction", "dir"},
    "order_type": {"ordertype", "ordtype"},
    "price": {"price", "px", "limitprice", "newprice"},
    "quantity": {"quantity", "qty", "size", "amount", "delta", "leavesqty", "newqty"},
    "owner": {"owner", "ownerid", "participantid", "traderid", "owneruuid", "participantuuid"},
    "timestamp_ns": {"timestampns", "tsns", "timens"},
}
# Native units suggest a link, never a multiplier. The reviewer supplies it.
_SCALED = {
    "timestamp_ns": {"timestamp", "ts", "time", "timestampms", "timestampus", "tsms", "tsus"},
    "quantity": {"lots", "lotcount", "qtylots", "sizelots", "quantitylots"},
    "price": {"pxticks", "priceticks", "pricecents", "limitpriceticks"},
}


def _variant(code: str | int, group: _Profile, selector: str, tabular: bool) -> dict[str, Any]:
    suggestion = _ACTIONS.get(str(code).lower())
    operation = OPERATIONS.get(suggestion) if suggestion else None
    candidates: dict[str, list[str]] = {}
    for path, types in sorted(group.fields.items()):
        if (
            path == selector
            or "array" in types
            or "object" in types
            or types["empty"] == group.rows
        ):
            continue
        name = _name(path, tabular)
        if tabular and name in _SIDE_FLAGS:
            candidates.setdefault("side", []).append(path)
        if tabular and name == "uid":
            # A generic UID might identify either an order or a participant.
            candidates.setdefault("order_id", []).append(path)
        for field, aliases in _NAMES.items():
            if name in aliases or name in _SCALED.get(field, set()):
                candidates.setdefault(field, []).append(path)
    # Keep every potential match in the report; fill only unambiguous links.
    fields: dict[str, Any] = {}
    for field, paths in candidates.items():
        if operation and field not in operation.required | operation.optional:
            continue
        if len(paths) != 1 or (tabular and _name(paths[0], tabular) == "uid"):
            fields[field] = None
        elif tabular and _name(paths[0], tabular) in _SIDE_FLAGS:
            fields[field] = {"path": paths[0], "codes": []}
        elif field == "timestamp_ns" and group.calendar[paths[0]]:
            path = paths[0]
            fields[field] = (
                {"path": path, "elapsed_since": None}
                if group.calendar[path] == group.fields[path]["string"]
                and group.offsets[path] in (0, group.calendar[path])
                else None
            )
        elif _name(paths[0], tabular) in _SCALED.get(field, set()):
            fields[field] = {"path": paths[0], "scale": None}
        else:
            fields[field] = paths[0]
    if operation:
        for field in sorted(operation.required):
            fields.setdefault(field, None)
    return {
        "value": code,
        "op": None,
        "quantity_mode": None,
        "fields": fields,
        "observations": {
            **group.observations(),
            "suggested_op": suggestion,
            "field_candidates": candidates,
        },
    }


def propose_mapping(
    source: Source, *, operation_field: str | None = None, input_format: str = "jsonl"
) -> dict[str, Any]:
    """Return an unreviewed JSON-ready draft in one pass, even for stdin."""
    selector = FieldPath(operation_field) if operation_field is not None else None
    tabular = input_format in CSV_DELIMITERS
    columns = [csv_column(selector)] if tabular and selector is not None else []
    profile = _Profile()
    groups: dict[str | int, _Profile] = {}
    candidates: set[str] = set()
    header_paths: tuple[str, ...] = ()
    paths: dict[tuple[str, str], str] = {}
    variant_fields = 0
    for number, row in commands(source, input_format, csv_columns=columns):
        try:
            if tabular:
                # The CSV reader already validates header width and preserves column order.
                if not header_paths:
                    header_paths = tuple(map(pointer, row))
                items = dict(zip(header_paths, row.values(), strict=True))
                profile.rows += 1
            else:
                items = dict(islice(walk(row, paths=paths), MAX_FIELDS + 1))
                profile.add(items, candidates)
            if tabular and profile.rows == 1:
                candidates.update(path for path in items if _name(path, tabular) in _SELECTORS)
                if operation_field is None and len(candidates) != 1:
                    raise RecordingError(
                        "expected one CSV operation column; select --operation-field "
                        "for native commands or use snapshot comparison for book rows"
                    )
            if operation_field is None:
                if profile.rows == 1 and len(candidates) == 1:
                    selector = FieldPath(next(iter(candidates)))
                if len(candidates) != 1:
                    selector = None
            if selector is None:
                continue
            try:
                code = label(lookup(row, selector))
            except RecordingError as exc:
                if operation_field is not None or tabular:
                    raise RecordingError(f"operation field {selector}: {exc}") from None
                selector = None
                continue
            if (
                tabular
                and operation_field is None
                and str(code).strip().casefold() in _NON_COMMANDS
            ):
                raise RecordingError(
                    f"{selector} looks like a side, instruction or non-command event; "
                    "confirm the command column with --operation-field"
                )
            if code not in groups:
                if len(groups) >= MAX_VARIANTS:
                    raise RecordingError(
                        f"more than {MAX_VARIANTS} operation codes; check --operation-field"
                    )
                groups[code] = _Profile()
            variant_fields += groups[code].add(items, tabular=tabular)
            if variant_fields > MAX_VARIANT_FIELDS:
                raise RecordingError(
                    f"more than {MAX_VARIANT_FIELDS} variant/field combinations, "
                    "inspect a smaller sample"
                )
        except RecordingError as exc:
            raise RecordingError(f"line {number}: {exc}") from None

    if tabular:
        # Every accepted CSV row belongs to exactly one group. Sum its shape
        # once per variant, keeping spelling and calendar hints variant-specific.
        for group in groups.values():
            for path, counts in group.fields.items():
                profile.fields.setdefault(path, Counter()).update(counts)
    return {
        "schema_version": 1,
        "reviewed": False,
        "operation_field": selector.text if selector is not None else None,
        "variants": (
            [_variant(code, group, selector.text, tabular) for code, group in groups.items()]
            if selector is not None
            else []
        ),
        "observations": {
            **profile.observations(),
            "operation_candidates": sorted(candidates),
            **({"input_format": input_format} if tabular else {}),
        },
    }
