"""Native captures are untrusted data, including ignored fields."""

from decimal import Decimal
from io import BytesIO, StringIO

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._input import MAX_LINE, records


def test_streaming_input_preserves_positions_and_decimal_text(tmp_path):
    data = b'\n{"size":0.123456789123456789}\r\n\n{"id":9007199254740993}'
    stream = BytesIO(data)
    expected = [(2, {"size": Decimal("0.123456789123456789")}), (4, {"id": 9007199254740993})]
    assert list(records(stream)) == expected
    assert not stream.closed
    path = tmp_path / "capture"
    path.write_bytes(data)
    assert list(records(str(path))) == expected
    with pytest.raises(RecordingError, match="regular file"):
        list(records(tmp_path))


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (b'{"nested":{"private":1,"private":2}}', "duplicate JSON key"),
        (b'{"private":-Infinity}', "non-finite"),
        (b'{"private":"\xff"}', "invalid UTF-8"),
        (b'{"private":', "invalid JSON"),
        (b'["private"]', "expected a JSON object"),
        (b" " * (MAX_LINE + 1), "exceeds"),
    ],
)
def test_bad_records_name_the_line_without_echoing_data(data, error):
    with pytest.raises(RecordingError, match=f"line 3: {error}") as exc:
        list(records(BytesIO(b"{}\n\n" + data)))
    assert "private" not in str(exc.value)


def test_empty_and_text_streams_are_diagnosed():
    with pytest.raises(RecordingError, match="no JSON"):
        list(records(BytesIO(b"  \r\n")))
    with pytest.raises(RecordingError, match="binary"):
        list(records(StringIO("{}")))


@pytest.mark.parametrize(
    ("number", "message"),
    [
        (b"9" * 65, "integer exceeds"),
        (b"0." + b"2" * 127, "decimal exceeds"),
    ],
)
def test_excessive_numeric_literals_are_rejected_consistently(number, message):
    with pytest.raises(RecordingError, match=message):
        list(records(BytesIO(b'{"private":' + number + b"}")))


def test_bom_aware_recording_input_matches_replay_loader(tmp_path):
    from tracebook.events import load_market_events

    path = tmp_path / "events.jsonl"
    path.write_text('{"op":"clear","symbol":"日本"}\n', encoding="utf-8-sig")
    assert list(records(path)) == [
        (1, {"op": "clear", "symbol": load_market_events(path)[0].symbol})
    ]


@pytest.mark.parametrize("prefix", [b"\xef\xbb\xbf", b"{}\n"])
def test_concatenated_or_duplicate_boms_are_diagnosed(prefix):
    with pytest.raises(RecordingError, match="unexpected BOM"):
        list(records(BytesIO(prefix + b"\xef\xbb\xbf{}")))


def test_invalid_json_exponents_cannot_be_silenced_by_the_callers_decimal_context():
    from decimal import InvalidOperation, localcontext

    with localcontext() as ctx:
        ctx.traps[InvalidOperation] = False
        with pytest.raises(RecordingError, match="line 1: invalid JSON decimal"):
            list(records(BytesIO(b'{"metadata":1e9999999999999999999999999999999}')))


@pytest.mark.parametrize(
    ("tail", "error"),
    [
        (b'{"payload":{"v":1,"v":2}}', "duplicate JSON key"),
        (b'{"x":NaN}', "non-finite JSON number"),
        (b'{"x":' + b"9" * 65 + b"}", "integer exceeds 64 digits"),
        (b'{"x":0.' + b"1" * 127 + b"}", "decimal exceeds 128 characters"),
        (b'{"x":2}{}', "invalid JSON at column 8"),
    ],
)
def test_reused_json_decoder_preserves_every_hook_after_a_long_valid_prefix(tail, error):
    rows = records(BytesIO(b'{"payload":{"v":1.2}}\n' * 500 + b"\n" + tail))
    for index in range(500):
        number, value = next(rows)
        assert number == index + 1
        assert value["payload"]["v"] == Decimal("1.2")
    with pytest.raises(RecordingError, match="line 502: " + error):
        next(rows)
