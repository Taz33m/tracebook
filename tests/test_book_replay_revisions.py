import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fixtures.faulty_book_replay_adapter import FaultyBookReplayAdapter as Faulty
from tracebook.book_replay import (
    BookReplayError,
    BookReplayEvent,
    minimize_book_replay_failure,
    run_book_replay_campaign,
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


class BadProbe(Reference):
    def apply(self, event, index):
        result = super().apply(event, index)
        if event.op == "probe":
            result = replace(result, outcome=Outcome("rejected", "BAD_PROBE"))
        return result


class NeedsSetup(BadProbe):
    def apply(self, event, index):
        if index == 1:
            return super().apply(event, index)
        return Reference.apply(self, event, index)


def test_paired_minimization_keeps_control_setup_and_validates_prefix_and_suffix():
    setup = BookReplayEvent("delete", "A", 3)
    probe = BookReplayEvent("probe", "A", None, "BUY", "1", "2")
    events = [setup, probe, setup]
    assert minimize_book_replay_failure(events, BadProbe).events == (probe,)
    result = minimize_book_replay_failure(events, BadProbe, control_factory=NeedsSetup)
    assert result.events == (setup, probe)
    assert result.control_runs == 3
    assert result.control_report.trace_hash == result.report.trace_hash
    assert result.original_control_report.trace_hash == result.original_report.trace_hash
    assert result.one_minimal


@pytest.mark.parametrize(
    "control,error", [(Faulty, "control diverged"), (Unavailable, "control protocol")]
)
def test_paired_minimization_requires_a_clean_control(control, error):
    with pytest.raises(BookReplayError, match=error):
        minimize_book_replay_failure(
            generate_book_replay_trace(4, 8), Faulty, control_factory=control
        )


def test_minimize_records_control_proof_with_real_adapters(tmp_path, capsys):
    trace, reduced = tmp_path / "original", tmp_path / "reduced"
    assert main(["generate", "--trace-seed", "0", "--events", "18", "--output", str(trace)]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "minimize",
                str(trace),
                "--events-output",
                str(reduced),
                "--control-cmd",
                CONTROL,
                "--candidate-cmd",
                CANDIDATE,
            ]
        )
        == 1
    )
    evidence = json.loads(capsys.readouterr().out)
    assert evidence["control_report"]["conformant"]
    assert evidence["control_report"]["trace"]["sha256"] == evidence["minimized_trace_sha256"]
    assert evidence["original_control_report"]["compared_events"] == 18


@pytest.mark.parametrize("candidate,count", [(Reference, 2), (Faulty, 1)])
def test_revision_campaign_accounts_for_every_control_session(candidate, count):
    result = run_book_replay_campaign(
        candidate, traces=2, events_per_trace=18, control_factory=Reference, verify_snapshots=True
    )
    saved = result.to_dict()
    assert len(saved["traces"]) == count
    assert all(row["control_report"]["compared_events"] == 18 for row in saved["traces"])
    extra = result.failure.minimization.control_runs if result.failure else 0
    assert saved["control_runs"] == count + extra
    assert result.conformant is (candidate is Reference)


@pytest.mark.parametrize("candidate", [Reference, Faulty])
def test_changed_control_engine_between_traces_or_prefix_replay_fails(candidate):
    versions = iter(("1", "2"))

    def changing(config):
        return Reference(config, engine_version=next(versions))

    with pytest.raises(BookReplayError, match="control engine metadata changed"):
        run_book_replay_campaign(candidate, traces=2, events_per_trace=8, control_factory=changing)


def test_failed_control_never_publishes_a_paired_campaign(tmp_path, monkeypatch):
    from tracebook.book_replay import cli

    monkeypatch.setattr(cli, "_control_factory", lambda args: Faulty)
    assert (
        main(
            [
                "campaign",
                "--output",
                str(tmp_path / "report"),
                "--control-cmd",
                "faulty",
                "--candidate-cmd",
                CONTROL,
            ]
        )
        == 2
    )
    assert not list(tmp_path.iterdir())


def test_probe_regression_walkthrough_from_sample_to_verified_revision(tmp_path, capsys):
    def adapter(revision):
        return shlex.join(
            [sys.executable, str(ROOT / "examples/book_replay_revisions.py"), revision]
        )

    assert main(["sample", str(tmp_path)]) == 0
    trace = tmp_path / "l3-book-replay-v1.jsonl"
    reduced = tmp_path / "regression.jsonl"
    evidence = tmp_path / "evidence.json"
    assert (
        main(
            [
                "minimize",
                str(trace),
                "--events-output",
                str(reduced),
                "--output",
                str(evidence),
                "--control-cmd",
                adapter("baseline"),
                "--candidate-cmd",
                adapter("first-per-price"),
            ]
        )
        == 1
    )
    result = json.loads(evidence.read_text())
    assert result["retained_event_indexes"] == [5, 6, 7, 8]
    assert result["book_replay_report"]["divergence"]["path"] == "$.observation.fills[1].price"
    capsys.readouterr()
    assert main(["inspect", str(reduced), "--explain"]) == 0
    walk = json.loads(capsys.readouterr().out)["explanation"]
    assert [s["order_id"] for s in walk["segments"]] == [10, 11, 12]
    args = ["recheck", str(evidence), "--events", str(trace), "--control-cmd", adapter("baseline")]
    for revision, expected, code in [
        ("first-per-price", "reproduced", 1),
        ("skip-first", "changed_failure", 1),
        ("fixed", "resolved", 0),
    ]:
        assert (
            main(
                [*args, "--repeat", "2", "--audit-deletions", "--candidate-cmd", adapter(revision)]
            )
            == code
        )
        output = json.loads(capsys.readouterr().out)
        assert output["verdict"] == expected
        assert output["control_status"] == "passed"
        if expected == "reproduced":
            assert output["deletion_audit"]["one_minimal"]
            assert len(output["deletion_audit"]["trials"]) == 3
