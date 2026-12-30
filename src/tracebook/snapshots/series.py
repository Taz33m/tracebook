"""Strict JSONL checkpoint streams, one indexed book per physical line."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Iterator

from .columns import Projection
from .model import Snapshot
from .read import decode, parse_document


def _checkpoint(data: object, spec: Projection, symbol: str | None) -> tuple[str, Snapshot]:
    if not isinstance(data, dict):
        raise ValueError("expected an indexed snapshot object")
    if data.get("type") == "snapshot":
        if set(data) != {"type", "index", "state"}:
            raise ValueError("protocol frame requires exactly type, index and state")
        return "protocol", parse_document(data, spec, symbol)
    if set(data) != {"index", "book"}:
        raise ValueError("expected a snapshot frame or exactly index and book")
    index = data["index"]
    if type(index) is not int or index < 0:
        raise ValueError("index must be a nonnegative JSON integer")
    book = parse_document(data["book"], spec, symbol)
    if book.checkpoint is not None:
        raise ValueError("nested protocol frame, provide one checkpoint index per line")
    return "native", replace(book, checkpoint=index)


def read_frames(
    lines: Iterable[bytes | str],
    *,
    source: str,
    mapping: Projection | None = None,
    symbol: str | None = None,
) -> Iterator[Snapshot]:
    """Decode lazily without ever guessing a checkpoint from the physical line number."""
    spec = mapping or Projection()
    previous = -1
    envelope = None
    for number, raw in enumerate(lines, 1):
        try:
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if number == 1:
                line = line.removeprefix("\ufeff")
            if not line.strip():
                raise ValueError("blank checkpoint line")
            kind, book = _checkpoint(decode(line), spec, symbol)
            if envelope is not None and kind != envelope:
                raise ValueError("cannot mix native and protocol frames in one export")
            if book.checkpoint is None or book.checkpoint <= previous:
                raise ValueError(f"expected a strictly increasing event index after {previous}")
            previous, envelope = book.checkpoint, kind
        except ValueError as exc:
            raise ValueError(f"{source}: line {number}: {exc}") from exc
        yield book
    if previous < 0:
        raise ValueError(f"{source}: expected at least one checkpoint")
