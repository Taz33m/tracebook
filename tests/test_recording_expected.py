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


@pytest.mark.parametrize(
    ("tail", "diagnostic"),
    [
        (b"", "event 1001: translated trace exceeds expected length at line 1003"),
        (b'{"op":"clear","symbol":"private"}', "event 1001: differs from expected fields symbol"),
        (b'{"op":"clear","symbol":"X"}\n' * 2, "event 1002: translated trace ended early"),
        (b'{"op":"clear","symbol":"X"}\n{"op":"private"}', "cannot load --expected"),
        (b'{"op":"clear","symbol":"X","symbol":"private"}', "cannot load --expected"),
        (b'{"op":"private","unused":' + b"[" * 5000, "cannot load --expected"),
    ],
)
def test_late_fixture_failure_keeps_reports_private(tmp_path, capsysbinary, tail, diagnostic):
    import json

    from tracebook.conformance.cli import main

    native = tmp_path / "native.jsonl"
    fixture = tmp_path / "expected.jsonl"
    mapping = tmp_path / "mapping.json"
    report = tmp_path / "report.json"
    row = b'{"op":"clear","symbol":"X"}\n'
    native.write_bytes(row * 1000 + b"\n\n" + row)
    fixture.write_bytes(row * 1000 + tail)
    mapping.write_text(json.dumps(_clear_mapping()))
    args = ["record", "check", str(native), "--mapping", str(mapping), "--expected", str(fixture)]
    for output in ([], ["--output", str(report)]):
        assert main(args + output) == 2
        out, err = capsysbinary.readouterr()
        assert not out and not report.exists()
        assert diagnostic.encode() in err
        assert b"private" not in err


def test_equal_events_only_materialize_the_dictionary_for_the_canonical_hash(monkeypatch):
    from io import BytesIO

    from tracebook.recording import check_recording

    calls = []
    original = MarketEvent.to_dict

    def project(event):
        calls.append(event.symbol)
        return original(event)

    monkeypatch.setattr(MarketEvent, "to_dict", project)
    native = BytesIO(b'{"op":"clear","symbol":"X"}\n{"op":"clear","symbol":"Y"}')
    expected = [MarketEvent("clear", "X"), MarketEvent("clear", "Y")]
    assert check_recording(native, _clear_mapping(), expected=expected)["events"] == 2
    assert calls == ["X", "Y"]


def test_custom_expected_projection_still_compares_fields_in_sorted_order():
    from io import BytesIO

    from tracebook.recording import RecordingError, check_recording

    class CustomExpected(MarketEvent):
        def __eq__(self, other):
            return True

        def to_dict(self):
            return {**super().to_dict(), "symbol": "private", "owner": 23, "timestamp_ns": 9}

    native = BytesIO(b'{"op":"clear","symbol":"X"}')
    with pytest.raises(RecordingError, match="fields owner, symbol, timestamp_ns at line 1"):
        check_recording(native, _clear_mapping(), expected=[CustomExpected("clear", "X")])
