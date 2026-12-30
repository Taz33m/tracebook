"""A synthetic source fixture with independently specified normalized commands."""

import json
from pathlib import Path

import pytest

from tracebook.conformance.model import canonical_event_jsonl_line, trace_sha256
from tracebook.events import load_market_events, replay_market_events
from tracebook.recording import (
    RecordingError,
    check_recording,
    propose_mapping,
    translate_recording,
)

EXAMPLE = Path(__file__).parents[1] / "examples" / "recording"
COMMANDS = EXAMPLE / "commands.jsonl"


def test_reviewed_example_matches_the_independent_normalized_trace_and_makers():
    mapping = json.loads((EXAMPLE / "reviewed.json").read_bytes())
    draft = propose_mapping(COMMANDS)
    assert draft["operation_field"] == mapping["operation_field"]
    assert [v["value"] for v in draft["variants"]] == [v["value"] for v in mapping["variants"]]
    assert draft["variants"][2]["observations"]["suggested_op"] is None
    expected = EXAMPLE / "expected.jsonl"
    events = list(translate_recording(COMMANDS, mapping))
    assert b"".join(map(canonical_event_jsonl_line, events)) == expected.read_bytes()
    assert check_recording(COMMANDS, mapping)["trace_sha256"] == trace_sha256(
        load_market_events(expected)
    )
    result = replay_market_events(events)
    assert result.applied_events == 7
    assert [(t.buy_order_id, t.sell_order_id, t.quantity) for t in result.trades] == [
        (502, 503, 1.0),
        (501, 503, 0.1),
    ]


def test_explicit_but_wrong_amendment_changes_fifo_priority_and_fails_oracle():
    mapping = json.loads((EXAMPLE / "reviewed.json").read_bytes())
    expected = load_market_events(EXAMPLE / "expected.jsonl")
    mapping["variants"][2].update(op="reduce", quantity_mode="removed")
    # Both names are valid. A field profile alone cannot settle the meaning.
    assert check_recording(COMMANDS, mapping)["events"] == 7
    with pytest.raises(RecordingError, match="event 4: differs from expected fields op"):
        check_recording(COMMANDS, mapping, expected=expected)
    result = replay_market_events(translate_recording(COMMANDS, mapping), strict=False)
    assert [t.buy_order_id for t in result.trades] == [501, 502]
    assert [rejection.event_index for rejection in result.rejections] == [6]


def test_fixture_verification_rejects_both_directions_of_length_drift():
    mapping = json.loads((EXAMPLE / "reviewed.json").read_bytes())
    expected = load_market_events(EXAMPLE / "expected.jsonl")
    with pytest.raises(RecordingError, match="event 7: .*exceeds"):
        check_recording(COMMANDS, mapping, expected=iter(expected[:-1]))
    with pytest.raises(RecordingError, match="event 8: .*ended early"):
        check_recording(COMMANDS, mapping, expected=iter(expected + expected))


def test_units_in_names_suggest_links_without_authorizing_a_multiplier():
    draft = propose_mapping(COMMANDS)
    fields = draft["variants"][0]["fields"]
    assert fields["price"] == {"path": "/order/px_ticks", "scale": None}
    assert fields["quantity"] == {"path": "/order/lots", "scale": None}
    assert fields["timestamp_ns"] == {"path": "/header/ts_us", "scale": None}
    draft["reviewed"] = True
    draft["variants"][0].update(op="new", quantity_mode="initial")
    with pytest.raises(RecordingError, match="scale must be a decimal string"):
        translate_recording(COMMANDS, draft)


def test_csv_and_nested_native_commands_produce_identical_fifo_evidence():
    source = EXAMPLE / "commands.csv"
    mapping = json.loads((EXAMPLE / "reviewed-csv.json").read_bytes())
    draft = propose_mapping(source, input_format="csv")
    assert draft["observations"]["rows"] == 7
    assert draft["operation_field"] == mapping["operation_field"]
    assert [v["value"] for v in draft["variants"]] == [v["value"] for v in mapping["variants"]]
    assert draft["variants"][0]["observations"]["fields"]["/Price Ticks"]["types"]["empty"] == 1
    expected = EXAMPLE / "expected.jsonl"
    result = translate_recording(source, mapping, input_format="csv")
    assert b"".join(map(canonical_event_jsonl_line, result)) == expected.read_bytes()
    nested = json.loads((EXAMPLE / "reviewed.json").read_bytes())
    assert check_recording(source, mapping, input_format="csv") == check_recording(COMMANDS, nested)
