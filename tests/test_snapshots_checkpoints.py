import json
from pathlib import Path

import pytest

from tracebook.conformance.cli import main
from tracebook.snapshots.read import parse_json

GO = Path(__file__).resolve().parents[1] / "examples/snapshots/go"


def _frame(index=0):
    return {"type": "snapshot", "index": index, "state": {"books": []}}


@pytest.mark.parametrize("stop", [0, 4, 5, None])
def test_reference_frame_round_trips_the_requested_event_boundary(stop, capsys):
    args = ["snapshot", str(GO / "events.jsonl")]
    if stop is not None:
        args += ["--at", str(stop)]
    assert main(args) == 0
    plain = json.loads(capsys.readouterr().out)
    assert main([*args, "--emit", "frame"]) == 0
    raw = capsys.readouterr().out
    index = 5 if stop is None else stop
    assert json.loads(raw) == {"type": "snapshot", "index": index, "state": plain}
    actual = parse_json(raw)
    assert actual.checkpoint == index and actual.levels == parse_json(json.dumps(plain)).levels


@pytest.mark.parametrize(
    "frame",
    [
        _frame(False),
        _frame(-1),
        _frame("1"),
        _frame(1.0),
        _frame(None),
        {**_frame(), "books": []},
        {**_frame(), "state": {"books": [], "bids": []}},
        {**_frame(), "state": {"books": [{"symbol": "X", "bids": [[1, 2]], "asks": []}]}},
        {"type": "snapshot", "state": {"books": []}},
        {"type": "snapshot", "index": 1, "books": []},
    ],
)
def test_protocol_frames_do_not_fall_back_to_permissive_export_rows(frame):
    with pytest.raises(ValueError):
        parse_json(json.dumps(frame))


def test_protocol_fields_and_units_cannot_be_reinterpreted():
    with pytest.raises(ValueError, match="remove the map"):
        parse_json(json.dumps(_frame()), {"quantity_unit": "0.1"})


def test_equal_books_at_conflicting_checkpoints_are_not_a_match(tmp_path, capsys):
    a, b = tmp_path / "before", tmp_path / "after"
    a.write_text(json.dumps(_frame(0)))
    b.write_text(json.dumps(_frame(2)))
    args = ["diff", str(a), str(b)]
    assert main(args) == 2
    output = capsys.readouterr()
    assert "different event checkpoints" in output.err and not output.out
    b.write_text(json.dumps(_frame(0)))
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["checkpoint"] == {"expected": 0, "actual": 0}
    assert "checkpoint" in report["checked"]


def test_native_sequence_number_is_never_an_event_index(tmp_path, capsys):
    expected = tmp_path / "frame"
    assert main(["snapshot", str(GO / "events.jsonl"), "--emit", "frame"]) == 0
    expected.write_text(capsys.readouterr().out)
    assert json.loads((GO / "depth.json").read_text())["sequence_num"] == 4
    args = [
        "diff",
        str(expected),
        str(GO / "depth.json"),
        "--actual-map",
        str(GO / "depth-map.json"),
        "--depth-only",
    ]
    assert main(args) == 0
    assert "Event checkpoint  expected 5, actual unknown" in capsys.readouterr().out
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["checkpoint"] == {"expected": 5, "actual": None}
    assert "checkpoint" in report["unchecked"]


def test_equal_truncated_outcomes_cannot_validate_two_later_snapshots(tmp_path, capsys):
    frame, outcomes = tmp_path / "frame", tmp_path / "outcomes"
    args = ["snapshot", str(GO / "events.jsonl"), "--emit"]
    assert main([*args, "frame"]) == 0
    frame.write_text(capsys.readouterr().out)
    assert main([*args, "outcomes", "--at", "4"]) == 0
    outcomes.write_text(capsys.readouterr().out)
    compare = ["diff", str(frame), str(frame), "--outcomes", str(outcomes), str(outcomes)]
    assert main(compare) == 2
    failed = capsys.readouterr()
    assert "4 outcomes" in failed.err and "event 5" in failed.err and not failed.out
    assert main([*args, "outcomes"]) == 0
    outcomes.write_text(capsys.readouterr().out)
    assert main([*compare, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "outcomes" in report["checked"] and "checkpoint" in report["checked"]


def test_initial_checkpoint_cannot_have_fills(tmp_path, capsys):
    frame, fills = tmp_path / "empty", tmp_path / "fills"
    frame.write_text(json.dumps(_frame()))
    fills.write_text('[{"symbol":"X","price":1,"quantity":1,"buy_order_id":1,"sell_order_id":2}]')
    assert main(["diff", str(frame), str(frame), "--fills", str(fills), str(fills)]) == 2
    assert "initial" in capsys.readouterr().err
