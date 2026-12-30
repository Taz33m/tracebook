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
