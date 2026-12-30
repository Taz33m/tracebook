"""Canonical, ordered replay prefixes for optional checkpoint input comparisons."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, Iterator

from ..conformance.model import canonical_event_jsonl_line
from ..events import MarketEvent
from .model import Snapshot


class EventPrefix:
    """Extend the canonical trace digest once per command, including rejections."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256()
        self.count = 0

    @property
    def sha256(self) -> str:
        return "sha256:" + self._hash.hexdigest()

    def append(self, event: MarketEvent) -> None:
        try:
            line = canonical_event_jsonl_line(event)
        except UnicodeError:
            raise ValueError(
                f"input event {self.count + 1} cannot be encoded as canonical UTF-8"
            ) from None
        self._hash.update(line)
        self.count += 1


_EMPTY = EventPrefix().sha256


@dataclass(frozen=True, kw_only=True)
class DeclaredSnapshot(Snapshot):
    """A digest supplied by the exporter, before independent rehashing."""

    input_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.input_sha256, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", self.input_sha256
        ):
            raise ValueError("input_sha256 requires sha256: followed by 64 lowercase hex digits")
        if (self.checkpoint == 0) != (self.input_sha256 == _EMPTY):
            raise ValueError("input_sha256 must identify the empty prefix exactly at index 0")


class InputCheck:
    """Require a matching declaration on both sides at every aligned index."""

    def __init__(self, trace: Iterable[MarketEvent] | None) -> None:
        self._last: str | None = None
        self._checked = 0
        self._events = iter(trace) if trace is not None else None
        self._prefix = EventPrefix()

    def _advance(self, events: Iterator[MarketEvent], index: int) -> str:
        while self._prefix.count < index:
            try:
                event = next(events)
            except StopIteration:
                raise ValueError(
                    f"event checkpoint {index}: --input-trace ended at event {self._prefix.count}"
                ) from None
            self._prefix.append(event)
        return self._prefix.sha256

    def observe(self, index: int, left: Snapshot, right: Snapshot) -> None:
        if not isinstance(left, DeclaredSnapshot) or not isinstance(right, DeclaredSnapshot):
            raise ValueError(f"event checkpoint {index}: both frames require input_sha256")
        if self._events is not None:
            first = self._prefix.count + 1
            digest = self._advance(self._events, index)
            wrong = [
                side
                for side, frame in (("expected", left), ("actual", right))
                if frame.input_sha256 != digest
            ]
            if wrong:
                window = f"event {index}" if first == index else f"events {first} through {index}"
                raise ValueError(
                    f"event checkpoint {index}: {' and '.join(wrong)} input_sha256 "
                    f"mismatch against --input-trace, inspect {window} and the exporter"
                )
        elif left.input_sha256 != right.input_sha256:
            raise ValueError(
                f"event checkpoint {index}: expected and actual input_sha256 differ, "
                "check the input order or use --input-trace to locate the mismatched export"
            )
        if left.input_sha256 == self._last:
            raise ValueError(
                f"event checkpoint {index}: repeated input_sha256 despite advancing index"
            )
        self._last = left.input_sha256
        self._checked += 1

    def summary(self, *, allow_suffix: bool) -> dict:
        report = {
            "mode": "declared" if self._events is None else "rehashed",
            "checkpoints": self._checked,
            "last_sha256": self._last,
            "hashed_events": self._prefix.count,
        }
        if self._events is not None:
            # An explicit end guard permits a comparison of just that prefix.
            # Validate the remaining trace without claiming to have hashed it.
            total = self._prefix.count
            for _ in self._events:
                if not allow_suffix:
                    raise ValueError(
                        f"--input-trace continues after final checkpoint {total}; "
                        f"use --expect-last {total} only for an intentional prefix"
                    )
                total += 1
            report["trace_events"] = total
        return report
