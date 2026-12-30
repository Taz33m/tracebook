"""A synthetic source fixture with independently specified normalized commands."""

import json
from pathlib import Path

from tracebook.conformance.model import canonical_event_jsonl_line, trace_sha256
from tracebook.events import load_market_events, replay_market_events
from tracebook.recording import check_recording, propose_mapping, translate_recording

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
