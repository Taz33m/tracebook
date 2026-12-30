"""Preserve wall-clock precision without applying a machine-local timezone."""

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._time import Clock


def test_elapsed_time_handles_midnight_fractional_seconds_and_leap_years():
    origin = Clock.parse("2024-02-28 23:59:59.999999999")
    assert origin.elapsed("2024-02-29T00:00:00") == 1
    assert origin.elapsed("2024-03-01 00:00:00.123") == 86400123000001


def test_explicit_offsets_convert_to_a_common_instant():
    origin = Clock.parse("2024-01-01T00:00:00Z")
    assert origin.elapsed("2023-12-31 19:00:00-05:00") == 0
    assert origin.elapsed("2024-01-01T05:30:00.000000009+05:30") == 9
    with pytest.raises(RecordingError, match="both include an offset"):
        origin.elapsed("2024-01-01 00:00:01")
    with pytest.raises(RecordingError, match="precedes"):
        origin.elapsed("2024-01-01 01:00:00+02:00")


@pytest.mark.parametrize(
    "raw",
    [
        None,
        12,
        "2024-01-01",
        "2023-02-29T03:00:00",
        "2024-01-01T25:00:00",
        "2024-01-01T01:01:60",
        "2024-01-01T00:00:00.0000000001",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00+24:00",
        "2024-01-01T00:00:00+12:99",
        "2024-01-01 00:00:00 EDT",
    ],
)
def test_ambiguous_dates_malformed_offsets_or_subnanoseconds_are_not_repaired(raw):
    with pytest.raises(RecordingError):
        Clock.parse(raw)
