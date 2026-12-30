"""Reviewed native commands enter the existing replay path."""

from io import BytesIO

import pytest

from tracebook.events import MarketEvent, replay_market_events
from tracebook.recording import RecordingError, propose_mapping, translate_recording

CAPTURE = (
    b'{"action":"add","sym":"ABC","id":1,"side":"BUY","orderType":"LIMIT","px":30,"qty":10}\n'
    b'{"action":"reduce","sym":"ABC","id":1,"delta":2}\n'
    b'{"action":"replace","sym":"ABC","id":1,"newQty":4}\n'
    b'{"action":"cancel","sym":"ABC","id":1}\n'
    b'{"action":"clear","sym":"ABC"}\n'
)


def reviewed():
    draft = propose_mapping(BytesIO(CAPTURE))
    draft["reviewed"] = True
    for item, op, mode in zip(
        draft["variants"],
        ["new", "reduce", "replace", "cancel", "clear"],
        ["initial", "removed", "remaining", None, None],
    ):
        item.update(op=op, quantity_mode=mode)
    return draft


def test_normalized_events_replay_without_a_second_interpretation():
    result = list(translate_recording(BytesIO(CAPTURE), reviewed()))
    assert all(isinstance(event, MarketEvent) for event in result)
    assert [e.op for e in result] == ["new", "reduce", "replace", "cancel", "clear"]
    assert replay_market_events(result[:2]).to_dict()["books"]["ABC"]["bids"] == [[30.0, 8.0, 1]]
    assert replay_market_events(result[:3]).to_dict()["books"]["ABC"]["bids"] == [[30.0, 4.0, 1]]
    replayed = replay_market_events(result)
    assert replayed.applied_events == 5
    assert replayed.cancellations == replayed.clears == 1


def test_translation_validates_every_rule_before_reading_and_snapshots_bindings():
    mapping = reviewed()
    source = BytesIO(CAPTURE)
    last = mapping["variants"].pop()
    mapping["variants"].append({"op": "ignored"})
    with pytest.raises(RecordingError):
        translate_recording(source, mapping)
    assert source.tell() == 0
    mapping["variants"][-1] = last
    events = translate_recording(source, mapping)
    last["fields"]["symbol"] = "/missing"
    assert len(list(events)) == 5


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (b'{"action":"unexpected-private"}', "unmapped operation at /action"),
        (b"{}", "operation field /action"),
        (b'{"action":"cancel","sym":"ABC"}', r"cancel.order_id \(/id\): missing"),
        (b'{"action":"cancel","sym":"ABC","id":"private"}', "expected a canonical integer"),
        (b'{"action":"reduce","sym":"ABC","id":1,"delta":null}', r"reduce.quantity \(/delta\)"),
    ],
)
def test_unmapped_or_incomplete_rows_fail_at_their_original_line(row, error):
    events = translate_recording(BytesIO(CAPTURE + b"\n" + row), reviewed())
    with pytest.raises(RecordingError, match="line 7: .*" + error) as exc:
        list(events)
    assert "private" not in str(exc.value)


def test_mixed_instructions_require_explicit_optional_price_and_validate_each_row():
    mapping = reviewed()
    market = b'{"action":"add","sym":"ABC","id":1,"side":"BUY","orderType":"MARKET","qty":2}'
    with pytest.raises(RecordingError, match="missing field at /px"):
        list(translate_recording(BytesIO(market), mapping))
    fields = mapping["variants"][0]["fields"]
    fields["price"] = {"path": "/px", "scale": "0.01", "optional": True}
    result = list(translate_recording(BytesIO(CAPTURE + market), mapping))
    assert result[0].price == 0.3
    assert result[-1].price == 0.0
    with pytest.raises(RecordingError, match="price is required"):
        list(translate_recording(BytesIO(market.replace(b"MARKET", b"LIMIT")), mapping))
    with pytest.raises(RecordingError, match="new.price"):
        list(
            translate_recording(
                BytesIO(market.replace(b'{"action"', b'{"px":null,"action"')), mapping
            )
        )
    fields["quantity"] = {"path": "/qty", "optional": True}
    with pytest.raises(RecordingError, match="requires this field"):
        translate_recording(BytesIO(market), mapping)


def test_explicit_partial_replace_requires_at_least_one_change():
    mapping = reviewed()
    fields = mapping["variants"][2]["fields"]
    fields["price"] = {"path": "/px", "optional": True}
    fields["quantity"] = {"path": "/newQty", "optional": True}
    price_only = b'{"action":"replace","sym":"ABC","id":1,"px":55}'
    event = next(translate_recording(BytesIO(price_only), mapping))
    assert (event.quantity, event.price) == (None, 55.0)
    with pytest.raises(RecordingError, match="replace requires price and/or quantity"):
        list(translate_recording(BytesIO(price_only.replace(b',"px":55', b"")), mapping))


def test_check_hashes_canonical_bytes_and_surfaces_missing_time_and_ownership():
    from tracebook.conformance.model import trace_sha256
    from tracebook.recording import check_recording

    summary = check_recording(BytesIO(CAPTURE), reviewed())
    assert summary == {
        "schema_version": 1,
        "kind": "recording_translation",
        "expected_trace_checked": False,
        "events": 5,
        "operations": {"new": 1, "cancel": 1, "replace": 1, "reduce": 1, "clear": 1},
        "order_types": {"LIMIT": 1},
        "anonymous_new_orders": 1,
        "events_without_timestamp": 5,
        "trace_sha256": trace_sha256(list(translate_recording(BytesIO(CAPTURE), reviewed()))),
    }


def test_expected_fixture_can_be_traced_to_noncontiguous_jsonl_source_lines():
    from tracebook.recording import check_recording

    expected = list(translate_recording(BytesIO(CAPTURE), reviewed()))
    changed = b"\n\n" + CAPTURE.replace(b'"delta":2', b'"delta":3')
    with pytest.raises(
        RecordingError, match="event 2: differs from expected fields quantity at line 4"
    ):
        check_recording(BytesIO(changed), reviewed(), expected=expected)
