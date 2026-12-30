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


def test_one_pass_only_materializes_requested_states_and_validates_the_tail(monkeypatch, capsys):
    from tracebook.snapshots import reference

    original = reference._iter_market_events
    reads: list[int] = []
    applied: list[int] = []
    snapshots = []

    def events(path):
        for index, event in enumerate(original(path), 1):
            assert len(reads) == index - 1
            assert len(applied) == min(3, index - 1)
            reads.append(index)
            yield event

    class Observed(reference.ReferenceEngineAdapter):
        def execute(self, event, index):
            applied.append(index)
            return super().execute(event, index)

        def snapshot(self):
            snapshots.append(len(applied))
            return super().snapshot()

    monkeypatch.setattr(reference, "_iter_market_events", events)
    monkeypatch.setattr(reference, "ReferenceEngineAdapter", Observed)
    assert main([*BASE, "--every", "2", "--initial", "--at", "3"]) == 0
    assert reads == [1, 2, 3, 4, 5]
    assert applied == [1, 2, 3]
    assert snapshots == [0, 2, 3]
    assert [json.loads(row)["index"] for row in capsys.readouterr().out.splitlines()] == snapshots


def test_bad_suffix_or_out_of_range_cutoff_invalidates_a_streamed_prefix(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(INPUT.read_text() + "{\n")
    args = ["snapshot", str(trace), "--emit", "frames", "--at", "2"]
    assert main(args) == 2
    result = capsys.readouterr()
    assert "line 6" in result.err
    assert [json.loads(line)["index"] for line in result.out.splitlines()] == [1, 2]

    assert main([*BASE, "--at", "6", "--every", "2"]) == 2
    result = capsys.readouterr()
    assert "--at" in result.err
    assert [json.loads(line)["index"] for line in result.out.splitlines()] == [2, 4]


def test_rejected_event_still_advances_the_frame_index(tmp_path, capsys):
    trace = tmp_path / "rejection.jsonl"
    create = INPUT.read_text().splitlines()[0]
    trace.write_text(create + "\n" + create + "\n")
    assert main(["snapshot", str(trace), "--emit", "frames"]) == 0
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["index"] == 1 and second["index"] == 2
    assert first["state"] == second["state"] and second["state"]["books"]
    assert main(["snapshot", str(trace), "--emit", "outcomes"]) == 0
    statuses = json.loads(capsys.readouterr().out)
    assert [item["status"] for item in statuses] == ["applied", "rejected"]


@pytest.mark.parametrize(
    ("options", "indexes"),
    [
        (["--initial", "--every", "2"], [0, 2, 4, 5]),
        (["--at", "3", "--every", "2"], [2, 3]),
        (["--at", "0"], [0]),
        (["--initial", "--at", "0"], [0]),
    ],
)
def test_input_digests_cover_every_command_without_changing_existing_frame_fields(
    options, indexes, capsys
):
    from tracebook.conformance.model import trace_sha256
    from tracebook.events import load_market_events

    events = load_market_events(INPUT)
    assert main([*BASE, *options]) == 0
    original = capsys.readouterr().out
    assert main([*BASE, "--input-digests", *options]) == 0
    frames = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert [f["index"] for f in frames] == indexes
    for f in frames:
        assert f.pop("input_sha256") == trace_sha256(events[: f["index"]])
    assert original == "".join(json.dumps(f, separators=(",", ":")) + "\n" for f in frames)


def test_rejected_duplicate_still_changes_the_declared_prefix(tmp_path, capsys):
    from tracebook.conformance.model import trace_sha256
    from tracebook.events import load_market_events

    path = tmp_path / "duplicate.jsonl"
    path.write_text((INPUT.read_text().splitlines()[0] + "\n") * 2)
    assert main(["snapshot", str(path), "--emit", "frames", "--input-digests"]) == 0
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["state"] == second["state"]
    assert first["input_sha256"] != second["input_sha256"]
    assert second["input_sha256"] == trace_sha256(load_market_events(path))


@pytest.mark.parametrize("emit", ["book", "frame", "fills", "outcomes"])
def test_digest_flag_cannot_silently_change_other_snapshot_formats(emit, capsys):
    assert main(["snapshot", str(INPUT), "--emit", emit, "--input-digests"]) == 2
    out, err = capsys.readouterr()
    assert not out and "--input-digests requires --emit frames" in err
