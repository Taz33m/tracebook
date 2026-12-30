import json
from pathlib import Path

import pytest

from tracebook.conformance.cli import main
from tracebook.snapshots.series import read_frames

INPUT = Path(__file__).parents[1] / "examples/snapshots/go/events.jsonl"
BASE = ["snapshot", str(INPUT), "--emit", "frames"]


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], [1, 2, 3, 4, 5]),
        (["--every", "2"], [2, 4, 5]),
        (["--initial", "--every", "2", "--at", "4"], [0, 2, 4]),
        (["--every", "10"], [5]),
        (["--initial", "--at", "0"], [0]),
        (["--at", "0"], [0]),
    ],
)
def test_periodic_and_final_indexes_round_trip_to_point_snapshots(options, expected, capsys):
    assert main([*BASE, *options]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [s.checkpoint for s in read_frames(lines, source="test")] == expected
    for line, index in zip(lines, expected, strict=True):
        assert main(["snapshot", str(INPUT), "--emit", "frame", "--at", str(index)]) == 0
        assert json.loads(line) == json.loads(capsys.readouterr().out)


def test_empty_input_produces_one_initial_state(tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(["snapshot", str(empty), "--emit", "frames", "--initial"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "type": "snapshot",
        "index": 0,
        "state": {"books": []},
    }


def test_invalid_arguments_do_not_start_a_series(capsys):
    for args in [
        [*BASE, "--every", "0"],
        [*BASE, "--every", "-1"],
        [*BASE, "--at", "-1"],
        ["snapshot", str(INPUT), "--every", "3"],
        ["snapshot", str(INPUT), "--emit", "frame", "--initial"],
    ]:
        assert main(args) == 2
        result = capsys.readouterr()
        assert result.err and not result.out
