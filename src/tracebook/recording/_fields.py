"""Object-only JSON Pointers shared by discovery and translation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator

from ._input import RecordingError

MAX_FIELDS = 512
MAX_DEPTH = 16
MAX_PATH = 512


def _validate_path(path: object) -> str:
    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or len(path) > MAX_PATH
        or path.count("/") > MAX_DEPTH
        or ("~" in path and re.search(r"~(?![01])", path))
        or not path.isprintable()
    ):
        raise RecordingError(
            f"expected an object JSON Pointer (e.g. /order/id, "
            f"max {MAX_DEPTH} keys and {MAX_PATH} printable characters)"
        )
    return path


def split_path(path: object) -> tuple[str, ...]:
    path = _validate_path(path)
    return tuple(key.replace("~1", "/").replace("~0", "~") for key in path[1:].split("/"))


@dataclass(frozen=True)
class FieldPath:
    """Validated lookup keys scoped to one mapping, with the original diagnostic spelling."""

    text: str
    keys: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", split_path(self.text))

    def __str__(self) -> str:
        return self.text


def csv_column(path: FieldPath) -> str:
    keys = path.keys
    if len(keys) != 1 or not keys[0] or keys[0].strip() != keys[0]:
        raise RecordingError(f"CSV needs a single column at {path}; escape literal / as ~1")
    return keys[0]


class CSVCell(Enum):
    """CSV has a present but empty cell, distinct from JSON null or absent paths."""

    EMPTY = "empty"


MISSING = object()


def lookup(row: dict[str, Any], path: str | FieldPath, *, optional: bool = False) -> Any:
    value = row
    keys = path.keys if isinstance(path, FieldPath) else split_path(path)
    for key in keys:
        if optional and isinstance(value, dict) and key not in value:
            return MISSING
        if not isinstance(value, dict) or key not in value:
            raise RecordingError(f"missing field at {path}")
        value = value[key]
    if value is CSVCell.EMPTY:
        if optional:
            return MISSING
        raise RecordingError(f"empty CSV cell at {path}")
    return value


def pointer(key: str) -> str:
    return "/" + key.replace("~", "~0").replace("/", "~1")


def walk(
    row: dict[str, Any],
    parent: str = "",
    *,
    paths: dict[tuple[str, str], str] | None = None,
) -> Iterator[tuple[str, Any]]:
    """Keep arrays opaque. An order command must correspond to one row."""
    if paths is None:
        paths = {}
    for key, value in row.items():
        # Keep validated field names only, bounded by the same shape budget.
        # The same leaf under a different parent still needs its own validation.
        identity = (parent, key)
        path = paths.get(identity)
        if path is None:
            path = _validate_path(parent + pointer(key))
            if len(paths) < MAX_FIELDS:
                paths[identity] = path
        yield path, value
        if isinstance(value, dict):
            yield from walk(value, path, paths=paths)


def label(value: object) -> str | int:
    """Bounded exact codes. Never merge a numeric code with its spelling."""
    if isinstance(value, str) and value.strip() and value.isprintable() and len(value) <= 64:
        return value
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) < 10**32:
        return value
    raise RecordingError("expected a short printable string or integer code")
