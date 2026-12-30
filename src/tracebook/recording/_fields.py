"""Object-only JSON Pointers shared by discovery and translation."""

from __future__ import annotations

import re
from typing import Any, Iterator

from ._input import RecordingError

MAX_DEPTH = 16
MAX_PATH = 512


def split_path(path: object) -> tuple[str, ...]:
    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or len(path) > MAX_PATH
        or path.count("/") > MAX_DEPTH
        or re.search(r"~(?![01])", path)
        or not path.isprintable()
    ):
        raise RecordingError(
            f"expected an object JSON Pointer (e.g. /order/id, "
            f"max {MAX_DEPTH} keys and {MAX_PATH} printable characters)"
        )
    return tuple(key.replace("~1", "/").replace("~0", "~") for key in path[1:].split("/"))


def lookup(row: dict[str, Any], path: str) -> Any:
    value = row
    for key in split_path(path):
        if not isinstance(value, dict) or key not in value:
            raise RecordingError(f"missing field at {path}")
        value = value[key]
    return value


def walk(row: dict[str, Any], parent: str = "") -> Iterator[tuple[str, Any]]:
    """Keep arrays opaque. An order command must correspond to one row."""
    for key, value in row.items():
        path = parent + "/" + key.replace("~", "~0").replace("/", "~1")
        split_path(path)
        yield path, value
        if isinstance(value, dict):
            yield from walk(value, path)
