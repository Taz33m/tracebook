"""Select a recording decoder explicitly, irrespective of the source name."""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from ._csv import table
from ._input import RecordingError, Source, open_source, records

CSV_DELIMITERS = {"csv": ",", "csv-semicolon": ";"}
INPUT_FORMATS = ("jsonl", *CSV_DELIMITERS)


def commands(
    source: Source, input_format: str, *, csv_columns: Iterable[str] = ()
) -> Iterator[tuple[int, dict[str, Any]]]:
    if input_format == "jsonl":
        yield from records(source)
    elif input_format in CSV_DELIMITERS:
        with open_source(source) as handle:
            yield from table(handle, csv_columns, delimiter=CSV_DELIMITERS[input_format])
    else:
        raise RecordingError("input_format must be jsonl, csv or csv-semicolon")
