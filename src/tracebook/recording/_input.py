"""Bounded JSON reads with physical source locations and no payload echoes."""

from __future__ import annotations

import codecs
import hashlib
import json
from contextlib import contextmanager
from decimal import MAX_EMAX, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterator, NoReturn, Protocol


class Reader(Protocol):
    """A binary source may be a pipe and need not support a second pass."""

    def read(self, size: int = -1, /) -> bytes: ...
    def readline(self, size: int = -1, /) -> bytes: ...


Source = str | Path | Reader
MAX_LINE = 1024 * 1024


class RecordingError(ValueError):
    """An unsafe, invalid or unresolved native recording or mapping."""


class DigestReader:
    """Opt-in byte digest taken before decoding BOMs, cell quoting or blank lines."""

    def __init__(self, stream: Reader) -> None:
        self._stream = stream
        self._digest = hashlib.sha256()

    def _record(self, data: bytes) -> bytes:
        if not isinstance(data, bytes):
            raise RecordingError("source digest requires a binary stream")
        self._digest.update(data)
        return data

    def read(self, size: int = -1, /) -> bytes:
        return self._record(self._stream.read(size))

    def readline(self, size: int = -1, /) -> bytes:
        return self._record(self._stream.readline(size))

    def fingerprint(self) -> str:
        return "sha256:" + self._digest.hexdigest()


@contextmanager
def open_source(source: Source) -> Iterator[Reader]:
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise RecordingError(f"expected a regular file: {path}")
        with path.open("rb") as handle:
            yield handle
    else:
        yield source


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RecordingError("duplicate JSON key")
        result[key] = value
    return result


def _integer(text: str) -> int:
    if len(text.lstrip("-")) > 64:
        raise RecordingError("integer exceeds 64 digits")
    return int(text)


def _decimal(text: str) -> Decimal:
    if len(text) > 128:
        raise RecordingError("decimal exceeds 128 characters")
    try:
        number = Decimal(text)
    except InvalidOperation:
        raise RecordingError("invalid JSON decimal") from None
    # Pure Python Decimal accepts exponents beyond the accelerated implementation.
    if not number.is_finite() or abs(number.adjusted()) > MAX_EMAX:
        raise RecordingError("invalid JSON decimal")
    return number


def _invalid_constant(_: str) -> NoReturn:
    raise RecordingError("non-finite JSON number")


def _decoder() -> json.JSONDecoder:
    return json.JSONDecoder(
        object_pairs_hook=_object,
        parse_int=_integer,
        parse_float=_decimal,
        parse_constant=_invalid_constant,
    )


def decode_object(
    data: bytes,
    location: str,
    *,
    native: bool = False,
    decoder: json.JSONDecoder | None = None,
) -> dict[str, Any]:
    if not isinstance(data, bytes):
        raise RecordingError(f"{location}: expected a binary stream")
    try:
        value = (decoder or _decoder()).decode(data.decode("utf-8"))
    except RecordingError as exc:
        raise RecordingError(f"{location}: {exc}") from None
    except UnicodeError:
        raise RecordingError(f"{location}: invalid UTF-8") from None
    except json.JSONDecodeError as exc:
        hint = " (select --input-format csv for command tables)" if native else ""
        raise RecordingError(f"{location}: invalid JSON at column {exc.colno}{hint}") from None
    except (RecursionError, ValueError):
        raise RecordingError(f"{location}: excessive nesting or invalid number") from None
    if not isinstance(value, dict):
        raise RecordingError(f"{location}: expected a JSON object")
    return value


def physical_lines(handle: Reader) -> Iterator[tuple[int, bytes]]:
    """Keep physical positions across both formats, even on a non-seekable pipe."""
    number = 0
    while line := handle.readline(MAX_LINE + 1):
        number += 1
        if not isinstance(line, bytes):
            raise RecordingError(f"line {number}: expected a binary stream")
        if len(line) > MAX_LINE:
            raise RecordingError(f"line {number}: exceeds {MAX_LINE} bytes")
        if number == 1:
            line = line.removeprefix(codecs.BOM_UTF8)
        if line.startswith(codecs.BOM_UTF8):
            raise RecordingError(f"line {number}: unexpected BOM after the start of the file")
        yield number, line


def records(source: Source) -> Iterator[tuple[int, dict[str, Any]]]:
    seen = False
    decoder = _decoder()
    with open_source(source) as handle:
        for number, line in physical_lines(handle):
            if not line.strip():
                continue
            seen = True
            yield number, decode_object(line, f"line {number}", native=True, decoder=decoder)
    if not seen:
        raise RecordingError("recording contains no JSON objects")
