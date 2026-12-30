"""CLI workflows that can run without an external adapter."""

import hashlib

import pytest

from tracebook.book_replay import (
    BookReplayError,
    book_replay_trace_seed,
    generate_book_replay_trace,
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
