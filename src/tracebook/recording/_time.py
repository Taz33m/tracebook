"""Calendar timestamps relative to an explicit origin, with no local timezone defaults."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from ._input import RecordingError

_CLOCK = re.compile(
    r"(?P<stamp>[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,9}))?"
    r"(?P<zone>Z|[+-][0-9]{2}:[0-9]{2})?"
)


@dataclass(frozen=True)
class Clock:
    nanoseconds: int
    has_offset: bool

    @classmethod
    def parse(cls, value: object) -> Clock:
        match = _CLOCK.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            raise RecordingError("expected YYYY-MM-DDTHH:MM:SS with optional fraction and offset")
        try:
            stamp = datetime.fromisoformat(match["stamp"])
        except ValueError:
            raise RecordingError("invalid calendar date or time") from None
        seconds = ((stamp.toordinal() * 24 + stamp.hour) * 60 + stamp.minute) * 60 + stamp.second
        zone = match["zone"]
        if zone and zone != "Z":
            hours, minutes = int(zone[1:3]), int(zone[4:])
            if hours > 23 or minutes > 59 or zone == "-00:00":
                raise RecordingError("invalid or unknown timestamp offset")
            seconds -= (1 if zone[0] == "+" else -1) * (hours * 3600 + minutes * 60)
        fraction = int((match["fraction"] or "").ljust(9, "0"))
        return cls(seconds * 1_000_000_000 + fraction, zone is not None)

    def elapsed(self, value: object) -> int:
        later = self.parse(value)
        if self.has_offset != later.has_offset:
            raise RecordingError("timestamp and origin must both include an offset or both omit it")
        if later.nanoseconds < self.nanoseconds:
            raise RecordingError("timestamp precedes the reviewed origin")
        return later.nanoseconds - self.nanoseconds
