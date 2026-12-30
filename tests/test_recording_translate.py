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
