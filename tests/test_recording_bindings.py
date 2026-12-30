"""Bindings keep IDs, participant identity, and enum meanings explicit."""

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._binding import bind


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("order_id", False),
        ("order_id", 0),
        ("order_id", "012"),
        ("owner", " 2"),
        ("timestamp_ns", -1),
        ("symbol", " X"),
        ("symbol", "X\n"),
        ("symbol", None),
        ("order_type", 1),
        ("side", -1),
        ("side", "B"),
    ],
)
def test_invalid_native_values_are_not_coerced(field, value):
    with pytest.raises(RecordingError):
        bind(field, "/value").read({"value": value})


def test_preserve_integer_identity_beyond_float_precision():
    original = 9007199254740993
    assert bind("order_id", "/n").read({"n": str(original)}) == original
    assert bind("timestamp_ns", "/n").read({"n": original}) == original


def test_constant_support_is_limited_to_descriptive_fields():
    assert bind("symbol", {"constant": "X"}).read({}) == "X"
    assert bind("owner", {"constant": "-1"}).read({}) == -1
    with pytest.raises(RecordingError, match="one of"):
        bind("side", {"constant": "S"})
    for field in ("order_id", "price", "quantity", "timestamp_ns"):
        with pytest.raises(RecordingError, match="from the recording"):
            bind(field, {"constant": 1})


def test_explicit_code_translation_is_typed_and_closed():
    spec = {"path": "/flag", "codes": [["1", "BUY"], [1, "SELL"]]}
    side = bind("side", spec)
    assert side.read({"flag": "1"}) == "BUY"
    assert side.read({"flag": 1}) == "SELL"
    # Even a canonical-looking value must be in the approved table.
    with pytest.raises(RecordingError, match="unmapped"):
        side.read({"flag": "SELL"})
    with pytest.raises(RecordingError, match="code"):
        side.read({"flag": True})
    assert bind("order_type", {"path": "/t", "codes": [["F", "FOK"]]}).read({"t": "F"}) == "FOK"


@pytest.mark.parametrize(
    ("field", "codes", "error"),
    [
        ("quantity", [[1, "BUY"]], "only valid"),
        ("side", {"1": "BUY"}, "pairs"),
        ("order_type", [["1", "UNKNOWN"]], "expected one of"),
        ("side", [[1, "BUY"], [1, "SELL"]], "duplicate"),
        ("side", [[1]], "normalized name"),
        ("side", [], "pairs"),
    ],
)
def test_malformed_code_tables_fail_even_when_unused(field, codes, error):
    with pytest.raises(RecordingError, match=error):
        bind(field, {"path": "/x", "codes": codes})
