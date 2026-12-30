"""The numbered lifecycle is independently specified and executable on real books."""

import json
from pathlib import Path

from tracebook.conformance.model import canonical_event_jsonl_line
from tracebook.events import load_market_events, replay_market_events
from tracebook.recording import check_recording, translate_recording

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recording/ids"
EXPECTED = EXAMPLE / "expected.jsonl"
RULES = EXAMPLE / "reviewed.json"


def test_uuid_references_across_markets_and_reuse_after_clear():
    source = EXAMPLE / "commands.jsonl"
    mapping = json.loads(RULES.read_bytes())
    report = check_recording(source, mapping, expected=load_market_events(EXPECTED))
    assert report["identifiers"] == {
        "order_id": {"mode": "first_seen", "distinct": 3},
        "owner": {"mode": "first_seen", "distinct": 2},
    }
    assert report["events"] == 10
    assert report["anonymous_new_orders"] == 1
    events = list(translate_recording(source, mapping))
    assert b"".join(map(canonical_event_jsonl_line, events)) == EXPECTED.read_bytes()
    assert [e.order_id for e in events] == [1, 1, 2, 1, 2, 3, 1, None, 2, 2]
    assert [e.owner for e in events if e.op == "new"] == [1, 2, 1, 2, -1]

    # The same UUID is active in both symbols at once. A sell with ID "7"
    # crosses first the UUID then ID "0007", leaving the other symbol intact.
    partial = replay_market_events(events[:6])
    assert [(t.symbol, t.buy_order_id, t.sell_order_id, t.quantity) for t in partial.trades] == [
        ("AAA", 1, 3, 3.0),
        ("AAA", 2, 3, 2.0),
    ]
    assert set(partial.active_order_ids["AAA"]) == {2}
    assert set(partial.active_order_ids["BBB"]) == {1}
    replay = replay_market_events(events)
    assert replay.applied_events == 10 and not any(replay.active_order_ids.values())


def test_single_reviewed_mapping_handles_padded_csv_and_jsonl_command_lifecycles():
    from io import BytesIO

    data = (EXAMPLE / "commands.csv").read_bytes()
    mapping = json.loads(RULES.read_bytes())
    expected = load_market_events(EXPECTED)
    report = check_recording(EXAMPLE / "commands.jsonl", mapping, expected=expected)
    for kind, rows in (("csv", data), ("csv-semicolon", data.replace(b",", b";"))):
        assert (
            check_recording(BytesIO(rows), mapping, input_format=kind, expected=expected) == report
        )
        events = translate_recording(BytesIO(rows), mapping, input_format=kind)
        assert b"".join(map(canonical_event_jsonl_line, events)) == EXPECTED.read_bytes()


def test_quoted_csv_names_keep_separators_escape_sequences_and_numeric_text_distinct():
    from io import BytesIO

    mapping = json.loads(RULES.read_bytes())
    commands = (
        "action,market,clientOrderId,participantId,side,price,qty,target,removed,remaining\r\n"
        'ADD,X,"desk,1","acct""a",BUY,100,1,,,\r\n'
        'ADD,X,"1E+3","acct,a",BUY,100,1,,,\r\n'
        'ADD,X,1000,"acct""a",BUY,100,1,,,\r\n'
        'DELETE,X,,,,,,"desk,1",,\r\n'
        "DELETE,X,,,,,,1E+3,,\r\n"
    )
    source = BytesIO(commands.encode("utf-8-sig"))
    events = list(translate_recording(source, mapping, input_format="csv"))
    assert [(e.order_id, e.owner) for e in events] == [(1, 1), (2, 2), (3, 1), (1, -1), (2, -1)]
