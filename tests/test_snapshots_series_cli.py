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


def test_differentiate_report_limit_from_per_checkpoint_depth_limit(tmp_path, capsys):
    a, b = tmp_path / "baseline", tmp_path / "candidate"

    def sample(i, qty):
        book = dict(bids=[[3, qty], [5, 1]], asks=[[8, 1], [10, qty]])
        return json.dumps(dict(index=i, book=book)) + "\n"

    a.write_text(sample(1, 2) + sample(2, 3))
    b.write_text(sample(1, 4) + sample(2, 3))
    args = ["diff", "--frames", str(a), str(b), "--symbol", "TEST", "--limit", "1"]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "TEST BID @ 3" in out and "TEST ASK" not in out and "1 more changed" in out
    assert main([*args, "--json"]) == 1
    full = json.loads(capsys.readouterr().out)
    assert full["symbol"] == "TEST" and full["depth_only"] is False
    assert len(full["first_difference"]["report"]["differences"]) == 2

    args.extend(["--levels-per-side", "1", "--depth-only"])
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Price-level totals only" in out and "Requested symbol  TEST" in out
    assert "Omitted levels  expected 4, actual 4" in out
    assert main([*args, "--json"]) == 0
    limited = json.loads(capsys.readouterr().out)
    assert limited["depth_only"] and "deeper_levels" in limited["unchecked"]
    assert limited["scope"]["expected_omitted_levels"] == 4

    b.write_text(sample(1, 4) + sample(2, 0))
    assert main(args) == 2
    error = capsys.readouterr()
    assert "candidate: line 2:" in error.err and not error.out


def test_native_mappings_keep_queue_and_owner_changes_across_markets(tmp_path, capsys):
    a, b, mapping = tmp_path / "before", tmp_path / "after", tmp_path / "fields.json"
    mapping.write_text(
        json.dumps(
            {
                "fields": {"quantity": "left", "side": "dir", "price": "tick"},
                "price_unit": "0.5",
                "side_values": {"B": "bid", "S": "ask"},
            }
        )
    )
    # Source IDs are scoped to their market. The second order in X
    # retains its quantity while moving to the head and changing owner.
    rows = [
        dict(symbol=symbol, order_id=oid, side="buy", owner=oid, price=100, quantity=1)
        for symbol in ("Y", "X")
        for oid in (1, 2)
    ]
    mapped = [
        dict(
            symbol=r["symbol"], order_id=r["order_id"], dir="B", owner=r["owner"], tick=200, left=1
        )
        for r in rows
    ]
    a.write_text("".join(json.dumps(dict(index=i, book=mapped)) + "\n" for i in (5, 9, 10)))
    changed = [rows[0], rows[1], dict(rows[3], owner=7), rows[2]]
    b.write_text(
        "".join(
            json.dumps(dict(index=i, book=book)) + "\n"
            for i, book in [(5, rows), (9, changed), (10, rows)]
        )
    )
    args = ["diff", "--frames", str(a), str(b), "--expected-map", str(mapping)]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "X BID @ 100" in out and "Y BID" not in out
    assert "order 2 owner 2 -> 7" in out and "shared position 1  1 -> 2" in out
    assert main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["projections"] == {"expected": json.loads(mapping.read_text())}
    assert report["order_coverage"]["shared_priority_queues"] == 6
    assert report["order_coverage"]["owners_compared"] == 12
    assert report["first_difference"]["index"] == 9
    assert report["sampling"]["skipped_events"] == 7
    assert main([*args, "--depth-only"]) == 0


def test_late_identifier_asymmetry_needs_an_explicit_depth_comparison(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    initial = json.dumps(dict(index=0, book=[])) + "\n"
    row = dict(symbol="X", price=10, quantity=2, side="buy")
    a.write_text(initial + json.dumps(dict(index=9, book=[dict(row, order_id=1)])))
    b.write_text(initial + json.dumps(dict(index=9, book=[row])))
    args = ["diff", "--frames", str(a), str(b)]
    assert main(args) == 2
    result = capsys.readouterr()
    assert not result.out and "event checkpoint 9" in result.err and "--depth-only" in result.err
    assert main([*args, "--depth-only"]) == 0


def test_guard_detects_identical_truncation_even_after_matching_states(tmp_path, capsys):
    a, b = tmp_path / "left", tmp_path / "right"
    for path in (a, b):
        path.write_text(_sample(2) + _sample(4))
    args = ["diff", "--frames", str(a), str(b), "--json"]
    assert main(args) == 0
    prefix = json.loads(capsys.readouterr().out)
    assert prefix["last_index"] == 4 and "expected_last_index" not in prefix
    assert "after_last_checkpoint" in prefix["unchecked"]

    for n in (2, 6):
        assert main([*args, "--expect-last", str(n)]) == 2
        result = capsys.readouterr()
        assert not result.out and f"--expect-last {n}" in result.err
        assert "both streams ended at event index 4" in result.err

    assert main([*args, "--expect-last", "4"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["expected_last_index"] == report["last_index"] == 4
    assert {"input_trace", "unsampled_events", "after_last_checkpoint"} <= set(report["unchecked"])

    b.write_text(_sample(2, 9) + _sample(4))
    assert main([*args, "--expect-last", "6"]) == 2
    assert not capsys.readouterr().out
    assert main([*args, "--expect-last", "4"]) == 1
    assert json.loads(capsys.readouterr().out)["first_difference"]["index"] == 2


def test_end_guard_accepts_index_zero_only_as_an_explicit_series_boundary(tmp_path, capsys):
    path = tmp_path / "initial"
    path.write_text(_sample(0))
    args = ["diff", str(path), str(path), "--expect-last"]
    assert main([*args, "0"]) == 2
    assert "--expect-last requires --frames" in capsys.readouterr().err
    assert main([*args, "-1", "--frames"]) == 2
    assert "--expect-last must be a nonnegative integer" in capsys.readouterr().err
    assert main([*args, "0", "--frames"]) == 0
    assert "Last checkpoint 0 matches (verified --expect-last 0)" in capsys.readouterr().out
