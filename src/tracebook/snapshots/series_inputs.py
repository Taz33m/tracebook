"""Canonical, ordered replay prefixes for optional checkpoint input comparisons."""

from __future__ import annotations

import hashlib

from ..conformance.model import canonical_event_jsonl_line
from ..events import MarketEvent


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
