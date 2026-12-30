"""Opaque identifiers belong to one recording and one normalized field."""

from __future__ import annotations

from ._input import RecordingError

MAX_TOKEN_BYTES = 256
MAX_IDENTIFIERS = 500_000


class IdentifierTable:
    """Number exact text in encounter order. Only aggregate counts leave the translator."""

    def __init__(self) -> None:
        self._numbers: dict[bytes, int] = {}

    def number(self, value: object) -> int:
        if not isinstance(value, str):
            raise RecordingError("first_seen requires a text identifier on every occurrence")
        if not value or not value.isprintable() or value != value.strip():
            raise RecordingError(
                "first_seen requires a nonempty printable identifier without surrounding whitespace"
            )
        # Store the exact UTF-8 bytes. A non-ASCII code point need not widen
        # every character of a long string kept in this table.
        key = value.encode("utf-8")
        if len(key) > MAX_TOKEN_BYTES:
            raise RecordingError(f"first_seen identifier exceeds {MAX_TOKEN_BYTES} UTF-8 bytes")
        number = self._numbers.get(key)
        if number is None:
            if len(self._numbers) >= MAX_IDENTIFIERS:
                raise RecordingError(
                    f"first_seen exceeds {MAX_IDENTIFIERS} distinct identifiers for this field"
                )
            number = len(self._numbers) + 1
            self._numbers[key] = number
        return number

    def summary(self) -> dict[str, str | int]:
        return {"mode": "first_seen", "distinct": len(self._numbers)}
