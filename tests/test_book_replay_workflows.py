"""CLI workflows that can run without an external adapter."""

import hashlib
import json

import pytest

from tracebook.book_replay import (
    PROFILE_NAME,
    BookReplayError,
    BookReplayEvent,
    BookReplayState,
    book_replay_trace_seed,
    book_replay_coverage_events,
    generate_book_replay_trace,
    inspect_book_replay,
    load_book_replay_events,
)
from tracebook.book_replay.cli import main

_TRACE_2_HASH = "53d219d02d7320890e2ef2a9125df621e924f09db4e7f07772d30de66b792cf6"


def test_generate_by_index_or_seed_recreates_identical_campaign_trace(tmp_path, capsys):
    seed = book_replay_trace_seed(20260831, 2)
    assert seed == 10644828502866079881
    for name, args in (
        ("by-index", ["--campaign-seed", "20260831", "--trace-index", "2"]),
        ("by-seed", ["--trace-seed", str(seed)]),
    ):
        path = tmp_path / name
        assert (
            main(
                [
                    "generate",
                    *args,
                    "--events",
                    "100",
                    "--output",
                    str(path),
                    "--expect-sha256",
                    _TRACE_2_HASH,
                ]
            )
            == 0
        )
        assert _TRACE_2_HASH in capsys.readouterr().out
        assert hashlib.sha256(path.read_bytes()).hexdigest() == _TRACE_2_HASH
        assert tuple(load_book_replay_events(str(path))) == generate_book_replay_trace(seed, 100)


@pytest.mark.parametrize(
    "args",
    [
        ["--campaign-seed", "1"],
        ["--campaign-seed", "1", "--trace-index", "0"],
        ["--trace-seed", "1", "--trace-index", "1"],
        ["--trace-seed", "1", "--expect-sha256", "0" * 64],
    ],
)
def test_generate_invalid_requests_leave_no_artifacts(args, tmp_path, capsys):
    assert main(["generate", *args, "--events", "10", "--output", str(tmp_path / "out")]) == 2
    assert "Error" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_generate_respects_existing_trace_and_validates_seed_inputs(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_bytes(b"previous")
    assert main(["generate", "--trace-seed", "0", "--events", "2", "--output", str(path)]) == 2
    assert path.read_bytes() == b"previous"
    with pytest.raises(BookReplayError, match="trace_index"):
        book_replay_trace_seed(0, True)
    with pytest.raises(BookReplayError, match="seed"):
        book_replay_trace_seed(2**64, 1)


def test_inspect_probe_reports_exact_fifo_segments_and_unchanged_queues(tmp_path, capsys):
    assert main(["sample", str(tmp_path)]) == 0
    capsys.readouterr()
    trace = tmp_path / f"{PROFILE_NAME}.jsonl"
    assert main(["inspect", str(trace), "--at-event", "8"]) == 0
    result = json.loads(capsys.readouterr().out)
    events = load_book_replay_events(str(trace))
    before = inspect_book_replay(iter(events), at_event=7)
    assert result["artifact_type"] == "tracebook.book-replay.inspection"
    assert "candidate_engine" not in result and "conformant" not in result
    assert result["event"] == events[7].to_dict()
    assert result["observation"]["fills"] == [
        {"price": "101", "quantity": "1.5"},
        {"price": "101", "quantity": "2.5"},
        {"price": "102", "quantity": "1"},
    ]
    assert result["trace"]["sha256"] == before["trace"]["sha256"]
    assert result["prefix"]["sha256"] != before["prefix"]["sha256"]
    assert result["prefix"]["operations"] == {"add": 6, "update": 1, "probe": 1}
    assert result["prefix"]["rejections"] == {}
    assert result["order_count"] == 6
    assert result["state"] == before["state"]
    assert result["state_hash"] == BookReplayState.from_dict(result["state"]).digest()
    assert result["state_hash"] == result["observation"]["state_hash"]
    assert "multiple-symbols" in result["prefix"]["semantic_coverage"]["uncovered"]


def test_inspect_empty_and_complete_prefixes_report_rejections_and_hashes(tmp_path):
    trace = tmp_path / "generated.jsonl"
    report = tmp_path / "inspection.json"
    assert main(["generate", "--trace-seed", "2", "--events", "18", "--output", str(trace)]) == 0
    assert main(["inspect", str(trace), "--output", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["prefix"]["rejections"] == {"ORDER_NOT_ACTIVE": 1, "DUPLICATE_ORDER_ID": 1}
    assert result["prefix"]["semantic_coverage"]["complete"]
    assert result["trace"]["sha256"] == result["prefix"]["sha256"]
    events = load_book_replay_events(str(trace))
    before = inspect_book_replay(events, at_event=16)
    inactive = inspect_book_replay(events, at_event=17)
    duplicate = inspect_book_replay(events, at_event=18)
    assert inactive["observation"]["outcome"]["reason"] == "ORDER_NOT_ACTIVE"
    assert duplicate["observation"]["outcome"]["reason"] == "DUPLICATE_ORDER_ID"
    for rejected in (inactive, duplicate):
        assert rejected["observation"]["outcome"]["status"] == "rejected"
        assert rejected["state"] == before["state"]
        assert (
            rejected["state_hash"] == rejected["observation"]["state_hash"] == before["state_hash"]
        )
        assert rejected["order_count"] == before["order_count"]
    assert result["state"] == duplicate["state"]
    for source in ([], events):
        initial = inspect_book_replay(source, at_event=0)
        assert initial["prefix"]["event_count"] == 0
        assert initial["event"] is initial["observation"] is None
        assert initial["state_hash"] == BookReplayState().digest()
    assert main(["inspect", str(trace), "--output", str(report)]) == 2
    assert json.loads(report.read_text()) == result


def test_inspect_rejects_bad_positions_and_invalid_suffixes_before_publication(tmp_path):
    trace = tmp_path / "trace.jsonl"
    output = tmp_path / "report.json"
    args = ["inspect", str(trace), "--output", str(output), "--at-event"]
    trace.write_text('{"op":"delete","order_id":1,"symbol":"TEST"}\n')
    for position in ("-1", "2"):
        assert main([*args, position]) == 2
    with pytest.raises(BookReplayError, match="at_event"):
        inspect_book_replay([], at_event=False)
    trace.write_text(trace.read_text() + "invalid\n")
    assert main([*args, "1"]) == 2
    assert set(tmp_path.iterdir()) == {trace}


def test_explain_priority_rejections_and_relocation():
    events = generate_book_replay_trace(3, 18)

    def explain(i):
        return inspect_book_replay(events, at_event=i, explain=True)["explanation"]

    upsize = explain(3)
    assert upsize["effect"] == "retained"
    assert upsize["before"]["position"] == upsize["after"]["position"] == 1
    assert upsize["after"]["quantity"] == "4"
    moved = explain(10)
    assert moved["effect"] == "requeued"
    assert moved["after"]["position"] == 2
    assert explain(17) == {"effect": "rejected", "before": None, "after": None}
    assert explain(18)["before"] == explain(18)["after"]


def test_explain_probe_identifies_fifo_sources_and_exact_remaining_quantity(tmp_path, capsys):
    assert main(["sample", str(tmp_path)]) == 0
    capsys.readouterr()
    assert (
        main(["inspect", str(tmp_path / f"{PROFILE_NAME}.jsonl"), "--at-event", "8", "--explain"])
        == 0
    )
    walk = json.loads(capsys.readouterr().out)["explanation"]
    assert [s["order_id"] for s in walk["segments"]] == [10, 11, 12]
    assert walk["segments"][-1]["partial"]
    assert (walk["stop"], walk["unfilled"]) == ("filled", "0")
    for price, stop in [("100", "limit"), ("99", "exhausted")]:
        probe = BookReplayEvent("probe", "TEST", None, "SELL", price, "12.000000000000000001")
        walk = inspect_book_replay((*generate_book_replay_trace(3, 4), probe), explain=True)[
            "explanation"
        ]
        assert walk["stop"] == stop
        assert walk["unfilled"] == ("5." if price == "100" else "0.") + "000000000000000001"


def test_inspection_localizes_first_capability_events_without_counting_future_events():
    trace = generate_book_replay_trace(123, 80)
    covered = book_replay_coverage_events(trace)
    assert covered["same-level-fifo"] == 2
    assert covered["price-relocation"] == 10
    assert covered["multiple-symbols"] == 15
    assert len(covered) == 11
    for capability, index in covered.items():
        before = inspect_book_replay(trace, at_event=index - 1, explain=True)["prefix"]
        assert capability not in before["first_coverage_events"]
        reached = inspect_book_replay(trace, at_event=index, explain=True)["prefix"]
        assert reached["first_coverage_events"][capability] == index
        assert set(reached["semantic_coverage"]["capabilities"]) == set(
            reached["first_coverage_events"]
        )


def test_revision_file_diagnostic_identifies_the_failing_control(tmp_path, capsys, monkeypatch):
    from tests.fixtures.faulty_book_replay_adapter import FaultyBookReplayAdapter
    from tracebook.book_replay import ReferenceBookReplayAdapter, cli

    monkeypatch.setattr(cli, "_control_factory", lambda args: FaultyBookReplayAdapter)
    monkeypatch.setattr(cli, "_candidate_factory", lambda args: ReferenceBookReplayAdapter)
    assert main(["sample", str(tmp_path)]) == 0
    assert (
        main(
            [
                "run",
                str(tmp_path / f"{PROFILE_NAME}.jsonl"),
                "--control-cmd",
                "old",
                "--candidate-cmd",
                "new",
                "--output",
                str(tmp_path / "report"),
            ]
        )
        == 0
    )
    messages = capsys.readouterr().err
    assert "Revision verdict resolved" in messages
    assert "Control" in messages and "event 3" in messages
