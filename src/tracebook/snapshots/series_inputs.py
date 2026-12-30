"""Canonical, ordered replay prefixes for optional checkpoint input comparisons."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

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
        self._hash.update(canonical_event_jsonl_line(event))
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

    def __init__(self) -> None:
        self._last: str | None = None
        self._checked = 0

    def observe(self, index: int, left: Snapshot, right: Snapshot) -> None:
        if not isinstance(left, DeclaredSnapshot) or not isinstance(right, DeclaredSnapshot):
            raise ValueError(f"event checkpoint {index}: both frames require input_sha256")
        if left.input_sha256 != right.input_sha256:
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

    def summary(self) -> dict:
        return {
            "mode": "declared",
            "checkpoints": self._checked,
            "last_sha256": self._last,
            "hashed_events": 0,
        }
