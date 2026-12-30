"""Interruptible line reads for both external adapter protocols."""

from __future__ import annotations

import os
import selectors
import threading
import time
from typing import Iterator, TextIO

MAX_FRAME_BYTES = 16 * 1024 * 1024


class FrameSizeError(ValueError):
    """An adapter response exceeded the protocol frame budget."""


def _chunks(stream: TextIO, stop: threading.Event) -> Iterator[bytes]:
    if os.name != "posix":
        # Windows selectors cannot monitor subprocess pipes.
        read_chunk = getattr(stream.buffer, "read1", stream.buffer.read)
        while not stop.is_set():
            block = read_chunk(65536)
            if not block:
                return
            yield block
        return
    fd = stream.fileno()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while not stop.is_set():
            if selector.select(timeout=0.05):
                chunk = os.read(fd, 65536)
                if not chunk:
                    return
                yield chunk


def pipe_lines(stream: TextIO, stop: threading.Event, *, diagnostic: bool = False) -> Iterator[str]:
    """Bound incomplete frames even if the adapter never sends a newline."""
    pending = bytearray()
    errors = "replace" if diagnostic else "strict"
    for chunk in _chunks(stream, stop):
        parts = chunk.split(b"\n")
        for index, part in enumerate(parts):
            if not diagnostic and len(pending) + len(part) > MAX_FRAME_BYTES:
                raise FrameSizeError(f"candidate stdout frame exceeds {MAX_FRAME_BYTES} bytes")
            pending.extend(part)
            if diagnostic and len(pending) > 4096:
                del pending[:-4096]
            if index < len(parts) - 1:
                yield pending.decode("utf-8", errors) + "\n"
                pending.clear()
    if pending and not stop.is_set():
        yield pending.decode("utf-8", errors)


def drain_readers(
    readers: tuple[threading.Thread, ...], stop: threading.Event, deadline: float
) -> bool:
    """Return whether both pipes reached EOF within the shared shutdown budget."""
    for reader in readers:
        reader.join(timeout=max(0.0, deadline - time.monotonic()))
    if all(not reader.is_alive() for reader in readers):
        return True
    # A descendant can keep a pipe open past the direct child's exit. Let
    # each reader release its own stream instead of racing a blocking read.
    stop.set()
    if os.name == "posix":
        for reader in readers:
            reader.join()
    return False
