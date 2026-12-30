"""Shape discovery never needs example payloads in the generated proposal."""

import json
from io import BytesIO

import pytest

from tracebook.recording import RecordingError, propose_mapping
from tracebook.recording._inspect import MAX_FIELDS, MAX_VARIANTS


def test_shape_reports_missing_nullable_and_changing_types_without_values():
    capture = BytesIO(
        b'{"order":{"qty":1,"flags":[true]},"account":"private"}\n'
        b'{"order":{"qty":1.2,"flags":false},"account":null}\n'
        b'{"order":{"qty":"1"}}'
    )
    profile = propose_mapping(capture)["observations"]
    assert profile["rows"] == 3
    fields = profile["fields"]
    assert fields["/order/qty"] == {
        "types": {"integer": 1, "number": 1, "string": 1},
        "missing": 0,
    }
    assert fields["/account"] == {"types": {"null": 1, "string": 1}, "missing": 1}
    assert fields["/order/flags"] == {"types": {"array": 1, "boolean": 1}, "missing": 1}
    assert "private" not in json.dumps(profile)


def test_field_budget_applies_across_rows():
    stream = BytesIO(b"".join(b'{"key%d":1}\n' % i for i in range(MAX_FIELDS + 1)))
    with pytest.raises(RecordingError, match=f"line {MAX_FIELDS + 1}: more than"):
        propose_mapping(stream)


def test_operation_variants_retain_exact_types_order_and_shapes():
    draft = propose_mapping(
        BytesIO(b'{"msgType":"1", "id":12}\n{"msgType":1, "q":4}\n{"msgType":"1","id":13}')
    )
    assert draft["operation_field"] == "/msgType"
    assert draft["schema_version"] == 1
    assert draft["reviewed"] is False
    first, second = draft["variants"]
    assert [first["value"], second["value"]] == ["1", 1]
    assert first["observations"]["rows"] == 2
    assert "/q" not in first["observations"]["fields"]
    assert second["observations"]["fields"]["/q"]["missing"] == 0
    assert json.loads(json.dumps(draft)) == draft


def test_late_ambiguity_does_not_select_an_arbitrary_operation():
    capture = b'{"op":"submit"}\n{"op":"cancel","nested":{"type":"extra"}}'
    draft = propose_mapping(BytesIO(capture))
    assert draft["operation_field"] is None
    assert draft["variants"] == []
    assert draft["observations"]["operation_candidates"] == ["/nested/type", "/op"]
    override = propose_mapping(BytesIO(capture), operation_field="/op")
    assert [v["value"] for v in override["variants"]] == ["submit", "cancel"]


def test_automatic_missing_label_requires_review_and_explicit_selection_fails():
    capture = b'{"event":"add"}\n{"event":false}'
    assert propose_mapping(BytesIO(capture))["operation_field"] is None
    with pytest.raises(RecordingError, match="line 2: operation field /event"):
        propose_mapping(BytesIO(capture), operation_field="/event")


def test_unbounded_operation_vocabulary_is_rejected():
    stream = BytesIO(b"".join(b'{"op":%d}\n' % i for i in range(MAX_VARIANTS + 1)))
    with pytest.raises(RecordingError, match="operation codes"):
        propose_mapping(stream)


def test_suggestions_expose_competing_sources_without_assigning_semantics():
    draft = propose_mapping(
        BytesIO(
            b'{"action":"ADD","order":{"id":1,"px":12.5,"qty":"4","dir":"B"},"delta":2}\n'
            b'{"action":"CANCEL","order_id":1,"qty":2,"sym":"ABC","tsNs":3}\n'
            b'{"action":"amend","leaves_qty":2}'
        )
    )
    add, cancel, amend = draft["variants"]
    assert add["observations"]["suggested_op"] == "new"
    assert add["observations"]["field_candidates"]["quantity"] == ["/delta", "/order/qty"]
    assert add["fields"] == {
        "order_id": "/order/id",
        "side": "/order/dir",
        "price": "/order/px",
        "symbol": None,
        "quantity": None,
        "order_type": None,
    }
    assert cancel["fields"] == {
        "order_id": "/order_id",
        "symbol": "/sym",
        "timestamp_ns": "/tsNs",
    }
    assert amend["observations"]["suggested_op"] is None
    assert amend["fields"]["quantity"] == "/leaves_qty"
    assert all(v["op"] is None and v["quantity_mode"] is None for v in draft["variants"])


def test_nested_event_envelope_is_not_itself_an_operation_code():
    row = b'{"event":{"action":"CLEAR","symbol":"S"}}'
    draft = propose_mapping(BytesIO(row))
    assert draft["operation_field"] == "/event/action"
    assert draft["observations"]["operation_candidates"] == ["/event/action"]
    assert draft["variants"][0]["fields"] == {"symbol": "/event/symbol"}


def test_wide_operation_cross_product_has_a_separate_budget(monkeypatch):
    from tracebook.recording import _inspect

    monkeypatch.setattr(_inspect, "MAX_VARIANT_FIELDS", 3)
    with pytest.raises(RecordingError, match="line 3: .*variant/field combinations"):
        propose_mapping(BytesIO(b'{"op":"A","x":1}\n{"op":"A","x":2}\n{"op":"B","x":3}'))


def test_scaled_and_unscaled_candidates_are_not_arbitrarily_ranked():
    draft = propose_mapping(
        BytesIO(b'{"action":"add","price":2,"px_ticks":200,"ts_ns":2,"ts_us":0.002}')
    )
    fields = draft["variants"][0]["fields"]
    assert fields["price"] is None
    assert fields["timestamp_ns"] is None


@pytest.mark.parametrize(
    "bad_row",
    [
        {"msg": {"label\n": 1}},
        {"x" * 511 + "~": 1},
        {"too": json.loads('{"deep":' * 16 + "1" + "}" * 16)},
    ],
)
def test_late_invalid_path_still_fails_even_when_unrelated_to_the_selector(bad_row):
    capture = b'{"op":"clear"}\n' * 30 + json.dumps({"op": "clear", **bad_row}).encode()
    with pytest.raises(RecordingError, match="line 31: expected an object JSON Pointer"):
        propose_mapping(BytesIO(capture))


def test_compiled_selector_preserves_empty_and_escaped_keys_through_late_ambiguity():
    capture = b'{"":{"a/b~":{"op":"cancel"}}}\n' * 20
    first = propose_mapping(BytesIO(capture))
    assert first["operation_field"] == "//a~1b~0/op"
    assert first["variants"][0]["observations"]["rows"] == 20
    late = capture + b'{"":{"a/b~":{"op":"cancel"}},"type":"clear"}'
    assert propose_mapping(BytesIO(late))["operation_field"] is None
    selected = propose_mapping(BytesIO(late), operation_field=first["operation_field"])
    assert selected["variants"][0]["observations"]["rows"] == 21
