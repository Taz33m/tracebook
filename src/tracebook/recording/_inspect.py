"""Summarize native command shapes without retaining individual rows."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any, Iterable

from ._fields import walk
from ._input import RecordingError, Source, records

MAX_FIELDS = 512
_TYPES = {
    int: "integer",
    Decimal: "number",
    str: "string",
    bool: "boolean",
    list: "array",
    dict: "object",
    type(None): "null",
}


class _Profile:
    def __init__(self) -> None:
        self.rows = 0
        self.fields: dict[str, Counter[str]] = {}

    def add(self, items: Iterable[tuple[str, Any]]) -> None:
        self.rows += 1
        for path, value in items:
            if path not in self.fields:
                if len(self.fields) >= MAX_FIELDS:
                    raise RecordingError(f"more than {MAX_FIELDS} distinct field paths")
                self.fields[path] = Counter()
            self.fields[path][_TYPES[type(value)]] += 1

    def observations(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "fields": {
                path: {
                    "types": dict(sorted(types.items())),
                    "missing": self.rows - sum(types.values()),
                }
                for path, types in sorted(self.fields.items())
            },
        }


def inspect_shapes(source: Source) -> dict[str, Any]:
    profile = _Profile()
    for number, row in records(source):
        try:
            profile.add(walk(row))
        except RecordingError as exc:
            raise RecordingError(f"line {number}: {exc}") from None
    return profile.observations()
