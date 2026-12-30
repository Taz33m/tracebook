"""Load the exact mapping checked by the recording and starter commands."""

from __future__ import annotations

import codecs
import os
import sys
from pathlib import Path

from .._paths import paths_overlap
from ..events import MarketReplayError, load_market_events
from ._input import RecordingError, decode_object, open_source

MAX_MAPPING = 8 * 1024 * 1024


def mapping_file(path: Path) -> tuple[dict, bytes]:
    with open_source(path) as handle:
        data = handle.read(MAX_MAPPING + 1)
    if len(data) > MAX_MAPPING:
        raise RecordingError(f"mapping exceeds {MAX_MAPPING} bytes")
    encoded = data.removeprefix(codecs.BOM_UTF8)
    return decode_object(encoded, "mapping"), encoded


def _same_recording(source: str, expected: Path) -> bool:
    if source != "-":
        return paths_overlap([source, expected])
    # Redirection can also open the expected fixture as standard input.
    try:
        descriptor = sys.stdin.buffer.fileno()
    except (AttributeError, OSError):
        return False
    try:
        return os.path.samestat(os.fstat(descriptor), expected.expanduser().stat())
    except FileNotFoundError:
        # Match file input by letting the normalized fixture loader explain the error.
        return False


def expected_events(source: str, path: Path | None):
    if path is not None and _same_recording(source, path):
        raise RecordingError("--expected must be independent of the native recording")
    try:
        expected = load_market_events(path) if path is not None else None
    except MarketReplayError:
        raise RecordingError("cannot load --expected as a normalized replay fixture") from None
    return expected
