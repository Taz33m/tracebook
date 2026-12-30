"""Select a recording decoder explicitly, irrespective of the source name."""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from ._csv import table
from ._input import RecordingError, Source, open_source, records

INPUT_FORMATS = ("jsonl", "csv")


def commands(
    source: Source, input_format: str, *, csv_columns: Iterable[str] = ()
) -> Iterator[tuple[int, dict[str, Any]]]:
    if input_format == "jsonl":
        yield from records(source)
    elif input_format == "csv":
        with open_source(source) as handle:
            yield from table(handle, csv_columns)
    else:
        raise RecordingError("input_format must be jsonl or csv")
