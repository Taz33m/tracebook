"""Load the exact mapping checked by the recording and starter commands."""

from __future__ import annotations

import codecs
import os
import sys
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Generator, Iterable, Iterator

from .._paths import paths_overlap
from ..events import MarketEvent, MarketReplayError, iter_market_events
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


@dataclass(frozen=True)
class _ExpectedFile:
    path: Path

    def __iter__(self) -> Generator[MarketEvent, None, None]:
        try:
            yield from iter_market_events(self.path)
        except (MarketReplayError, RecursionError):
            raise RecordingError("cannot load --expected as a normalized replay fixture") from None


def expected_events(source: str, path: Path | None) -> Iterable[MarketEvent] | None:
    if path is None:
        return None
    if _same_recording(source, path):
        raise RecordingError("--expected must be independent of the native recording")
    return _ExpectedFile(path)


@contextmanager
def open_expected(
    expected: Iterable[MarketEvent] | None,
) -> Iterator[Iterator[MarketEvent] | None]:
    """Close our files even on mismatch, leaving caller-owned iterators alone."""
    if isinstance(expected, _ExpectedFile):
        with closing(expected.__iter__()) as stream:
            # Reject missing files and invalid first events before waiting on stdin.
            first = next(stream, None)
            yield chain((first,), stream) if first is not None else stream
    else:
        yield iter(expected) if expected is not None else None
