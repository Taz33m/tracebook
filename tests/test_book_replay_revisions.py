import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fixtures.faulty_book_replay_adapter import FaultyBookReplayAdapter as Faulty
from tracebook.book_replay import (
    Outcome,
    ReferenceBookReplayAdapter as Reference,
    compare_book_replay_revisions,
    generate_book_replay_trace,
)
from tracebook.book_replay.cli import main

ROOT = Path(__file__).resolve().parents[1]
CONTROL = shlex.join([sys.executable, str(ROOT / "examples/book_replay_adapter.py")])
CANDIDATE = shlex.join([sys.executable, str(ROOT / "tests/fixtures/faulty_book_replay_adapter.py")])


class OtherFailure(Reference):
    def apply(self, event, index):
        return replace(super().apply(event, index), outcome=Outcome("rejected", "BAD_PRICE"))


class Unavailable(Reference):
    def apply(self, event, index):
        raise RuntimeError("unavailable")


@pytest.mark.parametrize(
    "control,candidate,verdict,code",
    [
        (Reference, Reference, "both_conform", 0),
        (Faulty, Reference, "resolved", 0),
        (Reference, Faulty, "regression", 1),
        (Faulty, Faulty, "same_failure", 1),
        (Faulty, OtherFailure, "different_failure", 1),
        (Unavailable, Reference, "operational_failure", 2),
        (Reference, Unavailable, "operational_failure", 2),
    ],
)
def test_two_revision_verdicts_use_the_same_trace(control, candidate, verdict, code):
    result = compare_book_replay_revisions(
        iter(generate_book_replay_trace(7, 18)), control, candidate
    )
    assert result.control.trace_hash == result.candidate.trace_hash
    assert (result.verdict, result.exit_code) == (verdict, code)


def test_run_compares_two_real_stdio_adapters(tmp_path, capsys):
    trace = tmp_path / "events.jsonl"
    assert main(["generate", "--trace-seed", "7", "--events", "18", "--output", str(trace)]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "run",
                str(trace),
                "--control-cmd",
                CONTROL,
                "--candidate-cmd",
                CANDIDATE,
                "--verify-snapshots",
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["verdict"] == "regression"
    assert result["control_report"]["compared_events"] == 18
    assert result["candidate_report"]["compared_events"] == 3
    assert result["control_report"]["verify_snapshots"]
