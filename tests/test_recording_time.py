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


@pytest.mark.parametrize(
    ("format_name", "rows"),
    [
        ("jsonl", b'{"op":"clear","when":"2021-08-01T01:02:03.004"}'),
        ("csv", b"op,when\nclear,2021-08-01 01:02:03.004"),
        ("csv-semicolon", b"op;when\nclear;2021-08-01 01:02:03.004"),
    ],
)
def test_calendar_binding_is_opt_in_for_every_input_format(format_name, rows):
    from io import BytesIO
    from tracebook.recording import translate_recording, propose_mapping

    draft = propose_mapping(BytesIO(rows), input_format=format_name)
    draft["reviewed"] = True
    [rule] = draft["variants"]
    rule["op"] = "clear"
    rule["fields"] = {
        "symbol": {"constant": "DEMO"},
        "timestamp_ns": {"path": "/when", "elapsed_since": "2021-08-01T00:00:00"},
    }
    [event] = translate_recording(BytesIO(rows), draft, input_format=format_name)
    assert event.timestamp_ns == 3_723_004_000_000
    rule["fields"]["timestamp_ns"]["elapsed_since"] = "2022-01-01T00:00:00"
    with pytest.raises(RecordingError, match=r"line [12]: clear.timestamp_ns .*precedes"):
        list(translate_recording(BytesIO(rows), draft, input_format=format_name))


def test_calendar_binding_rejects_field_or_transform_confusion_before_reading():
    from tracebook.recording._binding import bind

    spec = {"path": "/stamp", "elapsed_since": "2022-01-01T00:00:00"}
    with pytest.raises(RecordingError, match="only valid for timestamp_ns"):
        bind("quantity", spec)
    with pytest.raises(RecordingError, match="only one"):
        bind("timestamp_ns", {**spec, "scale": "0.01"})
    with pytest.raises(RecordingError, match="expected YYYY"):
        bind("timestamp_ns", dict(spec, elapsed_since=None))


def test_inspection_requests_an_origin_without_guessing_or_revealing_the_day():
    import json
    from io import BytesIO
    from tracebook.recording import propose_mapping

    rows = b"op;timestamp\nclear;2021-08-01 12:35:42.119\n"
    draft = propose_mapping(BytesIO(rows), input_format="csv-semicolon")
    [rule] = draft["variants"]
    assert rule["fields"]["timestamp_ns"] == {"path": "/timestamp", "elapsed_since": None}
    assert rule["observations"]["fields"]["/timestamp"]["calendar_text"] == 1
    assert "2021-" not in json.dumps(draft)
    mixed = propose_mapping(BytesIO(rows + b"clear;125\n"), input_format="csv-semicolon")
    assert mixed["variants"][0]["fields"]["timestamp_ns"] is None


@pytest.mark.parametrize("zone,other", [("", "Z"), ("+05:30", ""), ("Z", "-04:00")])
def test_calendar_hint_requires_a_single_offset_convention(zone, other):
    from io import BytesIO

    from tracebook.recording import propose_mapping

    records = ["op;timestamp", *(f"clear;2021-08-01 12:35:42{s}" for s in (zone, other))]
    draft = propose_mapping(BytesIO("\n".join(records).encode()), input_format="csv-semicolon")
    [rule] = draft["variants"]
    expected = {"path": "/timestamp", "elapsed_since": None} if zone and other else None
    assert rule["fields"]["timestamp_ns"] == expected


def test_timestamp_diagnostics_distinguish_a_missing_origin_from_a_bad_origin():
    from tracebook.recording._binding import bind

    with pytest.raises(RecordingError, match="requires a reviewed elapsed_since origin"):
        bind("timestamp_ns", "/timestamp").read({"timestamp": "2024-03-04 00:00:00"})
    with pytest.raises(RecordingError, match="elapsed_since: invalid calendar date"):
        bind("timestamp_ns", {"path": "/timestamp", "elapsed_since": "2024-02-31 00:00:00"})
