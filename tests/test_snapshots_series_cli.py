import io
import json
import sys

import pytest

from tracebook.conformance.cli import main


def _sample(index, quantity=1):
    book = dict(symbol="X", bids=[[1, quantity]], asks=[])
    return json.dumps(dict(index=index, book=book)) + "\n"


@pytest.mark.parametrize("stdin_first", [False, True])
def test_stream_either_input_and_keep_first_mismatch_after_recovery(
    tmp_path, monkeypatch, capsys, stdin_first
):
    path = tmp_path / "dump"
    path.write_text(_sample(0) + _sample(2, 2) + _sample(4))
    pipe = io.StringIO(_sample(0) + _sample(2) + _sample(4))
    monkeypatch.setattr(sys, "stdin", pipe)
    args = ["diff", "--frames", *(["-", str(path)] if stdin_first else [str(path), "-"])]
    assert main(args) == 1
    result = capsys.readouterr()
    assert not result.err
    assert "Different at 1 of 3 checkpoints" in result.out
    assert "First observed difference at event 2 (previous match 0, next match 4)" in result.out
    assert "X BID @ 1" in result.out and "Last checkpoint 4 matches" in result.out
    assert "2 sampled, 2 skipped (largest skip 1)" in result.out
    assert "unsampled_events" in result.out
    assert not pipe.closed
    pipe.seek(0)
    assert main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["artifact_type"] == "tracebook.snapshot.series_diff"
    assert report["schema_version"] == 1 and report["last_matches"]
    difference = report["first_difference"]["report"]["differences"][0]
    assert difference["expected"]["quantity"] == ("1" if stdin_first else "2")
    assert not pipe.closed


@pytest.mark.parametrize(
    "tail,reason",
    [
        (b"", "actual stream ended"),
        (b"\n", "actual.jsonl: line 2: blank checkpoint line"),
        (b"\xff", "actual.jsonl: line 2:"),
        (_sample(1).encode(), "actual.jsonl: line 2: expected a strictly increasing"),
        (_sample(3).encode(), "expected event index 2, actual 3"),
    ],
)
@pytest.mark.parametrize("fmt", [[], ["--json"]])
def test_invalid_suffix_suppresses_partial_diff(tmp_path, capsys, tail, reason, fmt):
    a, b = tmp_path / "expected.jsonl", tmp_path / "actual.jsonl"
    a.write_text(_sample(1, 2) + _sample(2))
    b.write_bytes(_sample(1).encode() + tail)
    assert main(["diff", "--frames", str(a), str(b), *fmt]) == 2
    out = capsys.readouterr()
    assert not out.out and reason in out.err


def test_series_does_not_silently_ignore_log_requests_or_share_stdin(capsys):
    assert main(["diff", "--frames", "-", "-"]) == 2
    assert "stdin" in capsys.readouterr().err
    for flag in ["--fills", "--outcomes"]:
        assert main(["diff", "--frames", "a", "b", flag, "c", "d"]) == 2
        out = capsys.readouterr()
        assert "--frames" in out.err and flag in out.err and not out.out
