"""Renumbering preserves references. Engine decisions still belong to replay."""

import json
from io import BytesIO
from pathlib import Path

import pytest

from tracebook.core.order import NO_OWNER, SelfTradePolicy
from tracebook.events import replay_market_events
from tracebook.recording import RecordingError, check_recording, translate_recording

BASE = Path(__file__).resolve().parents[1] / "examples/recording/ids"
RULES = json.loads((BASE / "reviewed.json").read_bytes())


def _add(order, side="BUY", owner=None):
    row = dict(action="ADD", clientOrderId=order, side=side, price=100, qty=5)
    if owner is not None:
        row["participantId"] = owner
    return row


def _stream(*commands):
    return BytesIO(
        b"".join(json.dumps({"market": "AAA", **command}).encode() + b"\n" for command in commands)
    )


def test_unknown_reference_before_submission_and_duplicate_active_id_remain_rejections():
    source = _stream(
        dict(action="DELETE", target="private"),
        _add("one"),
        _add("one"),
        dict(action="SHRINK", target="future", removed=1),
        dict(action="AMEND", target="future", remaining=1),
        _add("private"),
        _add("future"),
        dict(action="DELETE", target="private"),
        _add("private"),
    )
    events = list(translate_recording(source, RULES))
    assert [e.order_id for e in events] == [1, 2, 2, 3, 3, 1, 3, 1, 1]
    replay = replay_market_events(events, strict=False)
    assert [r.event_index for r in replay.rejections] == [1, 3, 4, 5]
    assert set(replay.active_order_ids["AAA"]) == {1, 2, 3}
    assert "private" not in json.dumps(replay.to_dict())


@pytest.mark.parametrize(
    ("first", "second", "owners", "trades"),
    [
        ("-1", "-1", [1, 1], 0),
        ("0001", "1", [1, 2], 1),
        ("client", "Client", [1, 2], 1),
        (None, None, [NO_OWNER, NO_OWNER], 1),
        ("client", None, [1, NO_OWNER], 1),
    ],
)
def test_owner_equality_drives_real_self_trade_prevention(first, second, owners, trades):
    source = _stream(_add("a", owner=first), _add("b", "SELL", second))
    events = list(translate_recording(source, RULES))
    assert [e.owner for e in events] == owners
    result = replay_market_events(events, self_trade_policy=SelfTradePolicy.CANCEL_INCOMING)
    assert len(result.trades) == trades
    source.seek(0)
    report = check_recording(source, RULES)
    assert report["anonymous_new_orders"] == owners.count(NO_OWNER)
    assert report["identifiers"]["owner"]["distinct"] == len(set(owners) - {NO_OWNER})


def test_namespace_and_lifecycle_are_independent_across_symbol_and_field_changes():
    source = _stream(
        _add("token-a", owner="token-b"),
        _add("token-b", owner="token-b"),
        dict(_add("token-b", owner="token-a"), market="BBB"),
        dict(action="RESET"),
        _add("token-b", owner="token-a"),
    )
    events = list(translate_recording(source, RULES))
    assert [(e.order_id, e.owner) for e in events] == [(1, 1), (2, 1), (2, 2), (None, -1), (2, 2)]
    result = replay_market_events(events)
    assert set(result.active_order_ids["AAA"]) == set(result.active_order_ids["BBB"]) == {2}


@pytest.mark.parametrize(
    ("field", "row"),
    [
        ("order_id", {"action": "DELETE", "target": 1}),
        ("order_id", {"action": "SHRINK", "target": 1, "removed": 1}),
        ("order_id", {"action": "AMEND", "target": 1, "remaining": 2}),
        ("order_id", _add(1)),
        ("owner", _add("next", owner=-1)),
        ("owner", dict(_add("next"), participantId=None)),
    ],
)
def test_late_raw_number_cannot_alias_a_previously_allocated_identity(field, row):
    source = _stream(_add("private", owner="private"), row)
    with pytest.raises(RecordingError, match=rf"line 2: \w+\.{field} .*first_seen requires") as exc:
        check_recording(source, RULES)
    assert "private" not in str(exc.value)
