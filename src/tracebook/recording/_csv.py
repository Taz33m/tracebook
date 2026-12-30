"""Strict comma-delimited command exports with physical source locations."""

from __future__ import annotations

import csv
from typing import BinaryIO, Iterator

from ._input import MAX_LINE, RecordingError, physical_lines


class _Lines:
    """Limit the whole logical record, even across quoted newlines."""

    def __init__(self, stream: BinaryIO) -> None:
        self.lines = physical_lines(stream)
        self.line = self.size = 0

    def __iter__(self) -> _Lines:
        return self

    def __next__(self) -> str:
        self.line, data = next(self.lines)
        self.size += len(data)
        if self.size > MAX_LINE:
            raise RecordingError(f"line {self.line}: CSV record exceeds {MAX_LINE} bytes")
        try:
            text = data.decode("utf-8")
        except UnicodeError:
            raise RecordingError(f"line {self.line}: invalid UTF-8") from None
        if "\0" in text:
            raise RecordingError(f"line {self.line}: unexpected NUL in CSV")
        return text


def rows(stream: BinaryIO) -> Iterator[tuple[int, list[str]]]:
    """Yield nonempty CSV records with the starting physical line number."""
    lines = _Lines(stream)
    reader = csv.reader(lines, strict=True)
    while True:
        start = lines.line + 1
        lines.size = 0
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise RecordingError(f"line {start}: invalid CSV: {exc}") from None
        if row:
            yield start, row
