"""Open a separate normalized comparison trace without retaining its commands."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Generator

from .._paths import paths_overlap
from ..events import MarketEvent, MarketReplayError
from ..events.market_replay import _iter_market_events


def _same_file(path: Path, frame: Path) -> bool:
    if frame != Path("-"):
        return paths_overlap([path, frame])
    # A frame stream redirected from a file can still alias the supplied trace.
    try:
        descriptor = sys.stdin.fileno()
    except (AttributeError, OSError):
        return False
    return os.path.samestat(path.stat(), os.fstat(descriptor))


def _events(path: Path) -> Generator[MarketEvent, None, None]:
    index = 1
    try:
        for event in _iter_market_events(path):
            yield event
            index += 1
    except (MarketReplayError, RecursionError):
        raise ValueError(f"--input-trace: invalid normalized replay near event {index}") from None


def input_events(path: Path, expected: Path, actual: Path) -> Generator[MarketEvent, None, None]:
    path = path.expanduser()
    if path == Path("-") or not path.is_file():
        raise ValueError("--input-trace requires a separate normalized replay file")
    if path.suffix.lower() not in {".jsonl", ".ndjson", ".csv", ".json"}:
        raise ValueError("--input-trace must end in .jsonl, .ndjson, .csv or .json")
    if any(_same_file(path, frame) for frame in (expected, actual)):
        raise ValueError("--input-trace must be separate from both frame streams")
    return _events(path)
