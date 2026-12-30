"""Strict delimiter-selected command exports with physical source locations."""

from __future__ import annotations

import csv
import re
import unicodedata
from typing import BinaryIO, Iterable, Iterator

from ._fields import CSVCell, MAX_FIELDS, MAX_PATH, pointer
from ._input import MAX_LINE, RecordingError, physical_lines


class _Lines:
    """Limit the whole logical record, even across quoted newlines."""

    def __init__(self, stream: BinaryIO, delimiter: str) -> None:
        self.delimiter = delimiter
        self.boundaries = re.compile('["' + re.escape(delimiter) + "]")
        self.lines = physical_lines(stream)
        self.line = 0
        self.begin_record()

    def begin_record(self) -> None:
        self.size = 0
        self.quoted_first = False
        self.columns = 1
        self.quoted = False

    def _guard(self, text: str) -> None:
        # csv.reader(strict=True) still accepts a bare quote inside an unquoted
        # field. Check openings and bound delimiters before allocating the row.
        if '"' not in text:
            # A continuation with no closing quote belongs entirely to one
            # cell. On ordinary lines, count delimiters without allocating matches.
            if not self.quoted:
                self.columns += text.count(self.delimiter)
                if self.columns > MAX_FIELDS:
                    raise RecordingError(f"line {self.line}: CSV exceeds {MAX_FIELDS} columns")
            return
        for match in self.boundaries.finditer(text):
            if match[0] == '"':
                index = match.start()
                if not self.quoted and index and text[index - 1] not in (self.delimiter, '"'):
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
        if self.size == 0:
            self.quoted_first = data.startswith(b'"')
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


def rows(stream: BinaryIO, delimiter: str = ",") -> Iterator[tuple[int, list[str]]]:
    for line, values, _ in _records(stream, delimiter):
        yield line, values


def _records(stream: BinaryIO, delimiter: str) -> Iterator[tuple[int, list[str], bool]]:
    """Yield nonempty CSV records with the starting physical line number."""
    lines = _Lines(stream, delimiter)
    reader = csv.reader(lines, strict=True, delimiter=delimiter)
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
            yield start, row, lines.quoted_first


def _header(names: list[str], number: int, delimiter: str, explicit: bool) -> None:
    if (
        not explicit
        and len(names) == 1
        and any(char in names[0] for char in (",", ";", "\t", "|") if char != delimiter)
    ):
        selected = "comma" if delimiter == "," else "semicolon"
        raise RecordingError(
            f"line {number}: expected {selected}-delimited CSV; "
            "select --input-format csv for commas or csv-semicolon for semicolons"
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
    stream: BinaryIO, required_columns: Iterable[str] = (), *, delimiter: str = ","
) -> Iterator[tuple[int, dict[str, str | CSVCell]]]:
    reader = _records(stream, delimiter)
    header = next(reader, None)
    if header is None:
        raise RecordingError("expected a CSV header")
    number, names, quoted = header
    required_columns = tuple(required_columns)
    _header(names, number, delimiter, quoted or names[0] in required_columns)
    for column in required_columns:
        if column not in names:
            raise RecordingError(
                f"line {number}: CSV header missing mapped column {pointer(column)}"
            )
    seen = False
    for number, row, _ in reader:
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
