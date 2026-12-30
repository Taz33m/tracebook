"""Strict comma-delimited command exports with physical source locations."""

from __future__ import annotations

import csv
import re
import unicodedata
from typing import BinaryIO, Iterable, Iterator

from ._fields import CSVCell, MAX_FIELDS, MAX_PATH, pointer
from ._input import MAX_LINE, RecordingError, physical_lines


class _Lines:
    """Limit the whole logical record, even across quoted newlines."""

    def __init__(self, stream: BinaryIO) -> None:
        self.lines = physical_lines(stream)
        self.line = 0
        self.begin_record()

    def begin_record(self) -> None:
        self.size = 0
        self.columns = 1
        self.quoted = False

    def _guard(self, text: str) -> None:
        # csv.reader(strict=True) still accepts a bare quote inside an unquoted
        # field. Check openings and bound delimiters before allocating the row.
        for match in re.finditer('[",]', text):
            if match[0] == '"':
                index = match.start()
                if not self.quoted and index and text[index - 1] not in ',"':
                    raise RecordingError(
                        f"line {self.line}: unexpected quote in CSV column {self.columns}"
                    )
                self.quoted = not self.quoted  # a doubled quote toggles twice
            elif not self.quoted:
                self.columns += 1
                if self.columns > MAX_FIELDS:
                    raise RecordingError(f"line {self.line}: CSV exceeds {MAX_FIELDS} columns")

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
        self._guard(text)
        return text


def rows(stream: BinaryIO) -> Iterator[tuple[int, list[str]]]:
    """Yield nonempty CSV records with the starting physical line number."""
    lines = _Lines(stream)
    reader = csv.reader(lines, strict=True)
    while True:
        start = lines.line + 1
        lines.begin_record()
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise RecordingError(f"line {start}: invalid CSV: {exc}") from None
        if row:
            yield start, row


def _header(names: list[str], number: int) -> None:
    if len(names) == 1 and any(delimiter in names[0] for delimiter in (";", "\t", "|")):
        raise RecordingError(
            f"line {number}: expected comma-delimited CSV; export the table with commas"
        )
    seen: dict[str, int] = {}
    for column, name in enumerate(names, 1):
        if (
            not name
            or name.strip() != name
            or not name.isprintable()
            or len(pointer(name)) > MAX_PATH
        ):
            raise RecordingError(f"line {number}: invalid CSV header at column {column}")
        canonical = unicodedata.normalize("NFKC", name).casefold()
        if canonical in seen:
            raise RecordingError(
                f"line {number}: duplicate CSV headers in columns {seen[canonical]} and {column}"
            )
        seen[canonical] = column


def table(
    stream: BinaryIO, required_columns: Iterable[str] = ()
) -> Iterator[tuple[int, dict[str, str | CSVCell]]]:
    reader = rows(stream)
    header = next(reader, None)
    if header is None:
        raise RecordingError("expected a CSV header")
    number, names = header
    _header(names, number)
    for column in required_columns:
        if column not in names:
            raise RecordingError(
                f"line {number}: CSV header missing mapped column {pointer(column)}"
            )
    seen = False
    for number, row in reader:
        if len(row) != len(names):
            raise RecordingError(
                f"line {number}: expected {len(names)} CSV columns, found {len(row)}"
            )
        if row == names:
            raise RecordingError(
                f"line {number}: repeated CSV header; combine exports with one header"
            )
        seen = True
        yield number, {name: value or CSVCell.EMPTY for name, value in zip(names, row)}
    if not seen:
        raise RecordingError("no CSV commands after the header")
