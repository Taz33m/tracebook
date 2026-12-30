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


@pytest.mark.parametrize("number", ["123.0000000000000001", "1e999", "1e-999", 9007199254740993])
def test_amounts_must_round_trip_through_the_replay_format(number):
    with pytest.raises(RecordingError, match="lose precision"):
        bind("price", "/px").read({"px": number})


@pytest.mark.parametrize("value", [" 3", "1_0", True, None, {}, [], "NaN", "inf", "0", "-5"])
def test_malformed_or_signed_quantities_do_not_infer_an_operation(value):
    with pytest.raises(RecordingError, match="decimal|positive"):
        bind("quantity", "/q").read({"q": value})


def test_accept_exact_decimal_round_trips_and_preserve_market_zero_price():
    assert bind("quantity", "/q").read({"q": "0.12300"}) == 0.123
    assert bind("price", "/px").read({"px": 0}) == 0


def test_explicit_units_remain_exact_with_small_application_precision():
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 3
        price = bind("price", {"path": "/ticks", "scale": "0.0025"})
        assert price.read({"ticks": 40203}) == 100.5075
        size = bind("quantity", {"path": "/lots", "scale": "0.01"})
        assert size.read({"lots": "125.5"}) == 1.255
        nanos = bind("timestamp_ns", {"path": "/s", "scale": "1e9"})
        assert nanos.read({"s": "1700000000.123456789"}) == 1700000000123456789
        with pytest.raises(RecordingError, match="integral nanoseconds"):
            nanos.read({"s": "0.0000000001"})


@pytest.mark.parametrize("scale", [0.01, "-2", "0", "1e999", None])
def test_invalid_scales_fail_at_review_time(scale):
    with pytest.raises(RecordingError, match="scale"):
        bind("price", {"path": "/px", "scale": scale})


def test_scaling_never_applies_to_order_identity():
    with pytest.raises(RecordingError, match="scaling only"):
        bind("order_id", {"path": "/id", "scale": "10"})


def test_binding_object_accepts_a_plain_path_without_accepting_expressions():
    assert bind("quantity", {"path": "/quantity"}).read({"quantity": "3"}) == 3.0
    for invalid in [
        {"path": "/q", "optional": "true"},
        {"path": "/q", "script": "convert()"},
        {"path": "/q", "scale": "1", "codes": [["A", "BUY"]]},
        {"path": {"path": "/q", "scale": "2"}, "optional": True},
        {"path": "/q", "constant": 4},
    ]:
        with pytest.raises(RecordingError):
            bind("quantity", invalid)


@pytest.mark.parametrize("sign", ["+", "-"])
@pytest.mark.parametrize("trap", [True, False])
def test_excessive_text_exponents_are_rejected_across_decimal_implementations(sign, trap):
    from decimal import InvalidOperation, localcontext

    with localcontext() as context:
        context.traps[InvalidOperation] = trap
        with pytest.raises(RecordingError, match="invalid decimal number"):
            bind("price", "/p").read({"p": "1e" + sign + "9" * 30})
