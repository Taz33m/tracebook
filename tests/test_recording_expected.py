"""Expected recordings use the normalized replay parser, including late validation."""

from contextlib import closing

import pytest

from tracebook.events import MarketEvent, MarketReplayError, iter_market_events, load_market_events


@pytest.mark.parametrize(
    ("extension", "data"),
    [
        ("jsonl", '\n{"op":"clear","symbol":"X"}\n{"op":"cancel","order_id":0,"symbol":"X"}'),
        ("ndjson", '{"op":"clear","symbol":"X"}\n{"op":"new","op":"cancel"}'),
        ("csv", "op,symbol,order_id\r\nclear,X,\r\ncancel,X,0"),
        ("json", '{"events":[{"op":"clear","symbol":"X"},{"op":"cancel","symbol":"X"}]}'),
    ],
)
def test_stream_validates_events_on_demand_with_same_diagnostic_as_list(tmp_path, extension, data):
    path = tmp_path / f"events.{extension}"
    events = iter_market_events(path)
    path.write_text(data, encoding="utf-8-sig")
    with closing(events):
        assert next(events) == MarketEvent("clear", "X")
        with pytest.raises(MarketReplayError) as lazy:
            next(events)
    with pytest.raises(MarketReplayError) as eager:
        load_market_events(path)
    assert str(lazy.value) == str(eager.value)


def _clear_mapping():
    return {
        "schema_version": 1,
        "operation_field": "/op",
        "reviewed": True,
        "variants": [{"value": "clear", "op": "clear", "fields": {"symbol": "/symbol"}}],
    }


def test_early_mismatch_stops_both_file_readers_and_closes_inputs(tmp_path, monkeypatch):
    from pathlib import Path

    from tracebook.recording import RecordingError, check_recording
    from tracebook.recording._files import expected_events

    source = tmp_path / "source.jsonl"
    fixture = tmp_path / "fixture.ndjson"
    source.write_bytes(b'{"op":"clear","symbol":"X"}\n{')
    fixture.write_bytes(b'{"op":"clear","symbol":"Y"}\n{"op":"private"}')
    opened = []
    original = Path.open

    def track(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", track)
    with pytest.raises(RecordingError, match="event 1: differs from expected fields symbol") as exc:
        check_recording(source, _clear_mapping(), expected=expected_events(str(source), fixture))
    assert "private" not in str(exc.value)
    assert len(opened) == 2
    assert all(handle.closed for handle in opened)


def test_short_circuit_keeps_caller_owned_streams_open():
    from io import BytesIO

    from tracebook.recording import RecordingError, check_recording

    source = BytesIO(b'{"op":"clear","symbol":"X"}\n{')
    expected = (MarketEvent("clear", symbol) for symbol in ("Y", "Z"))
    with pytest.raises(RecordingError, match="event 1: differs"):
        check_recording(source, _clear_mapping(), expected=expected)
    assert next(expected).symbol == "Z"
    assert source.read() == b"{"


def test_missing_expected_file_fails_before_waiting_for_the_native_stream(tmp_path):
    from io import BytesIO

    from tracebook.recording import RecordingError, check_recording
    from tracebook.recording._files import expected_events

    native = BytesIO(b"unread data")
    with pytest.raises(RecordingError, match="cannot load --expected"):
        check_recording(
            native, _clear_mapping(), expected=expected_events("unused", tmp_path / "missing.jsonl")
        )
    assert native.tell() == 0
