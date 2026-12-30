"""Check the per-event snapshot option through comparison, CLI and reduction."""

import json
import sys
from pathlib import Path

import pytest

from tracebook.book_replay import (
    BookReplayError,
    BookReplayState,
    ReferenceBookReplayAdapter,
    generate_book_replay_trace,
    run_book_replay,
    run_book_replay_campaign,
)
from tracebook.book_replay import cli


class _SnapshotPeer:
    """Expose a snapshot independently of the state used to emit observations."""

    def __init__(self, config):
        self.inner = ReferenceBookReplayAdapter(config)
        self.metadata = self.inner.metadata
        self.index = 0
        self.snapshots = []
        self.closed = False

    def apply(self, event, index):
        self.index = index
        return self.inner.apply(event, index)

    def snapshot(self):
        self.snapshots.append(self.index)
        return self.inner.snapshot()

    def close(self):
        self.closed = True
        self.inner.close()


class _TransientDrift(_SnapshotPeer):
    def snapshot(self):
        actual = super().snapshot()
        return BookReplayState() if self.index == 2 else actual


def test_per_event_snapshots_catch_a_transient_inconsistent_hash():
    events = generate_book_replay_trace(1, 4)
    assert run_book_replay(events, _TransientDrift).conformant
    report = run_book_replay(events, _TransientDrift, verify_snapshots=True)
    assert report.operational_failure
    assert report.compared_events == 2
    assert report.divergence.kind == "invalid_state_hash"
    assert report.divergence.reference == BookReplayState().digest()
    assert report.divergence.event == events[1].to_dict()
    assert report.to_dict()["verify_snapshots"] is True


@pytest.mark.parametrize("count,expected", [(0, [0]), (1, [1]), (3, [1, 2, 3])])
def test_snapshot_verification_checks_each_boundary_once(count, expected):
    peers = []

    def factory(config):
        peers.append(_SnapshotPeer(config))
        return peers[-1]

    events = generate_book_replay_trace(123, 3)[:count]
    report = run_book_replay(events, factory, verify_snapshots=True)
    assert report.conformant
    assert peers[0].closed
    assert peers[0].snapshots == expected
    assert report.final_state_hash == peers[0].inner.snapshot().digest()


def test_failed_snapshot_digest_is_a_protocol_failure_with_clean_shutdown():
    class BadState(BookReplayState):
        def digest(self):
            raise ValueError("snapshot serialization failed")

    class Peer(_SnapshotPeer):
        def snapshot(self):
            return BadState()

    report = run_book_replay(generate_book_replay_trace(1, 2), Peer, verify_snapshots=True)
    assert report.operational_failure
    assert report.compared_events == 1
    assert "snapshot serialization failed" in report.divergence.snapshot_error


def test_campaign_checks_failed_prefix_and_reduction_trials_in_same_mode():
    result = run_book_replay_campaign(
        _TransientDrift, traces=2, events_per_trace=5, verify_snapshots=True
    )
    assert result.to_dict()["verify_snapshots"] is True
    assert len(result.traces) == 1
    assert result.failure.original_report.compared_events == 2
    reduced = result.failure.minimization
    assert len(reduced.events) == 2
    assert reduced.report.verify_snapshots
    assert reduced.report.divergence == result.failure.original_report.divergence


@pytest.mark.parametrize("command", ["run", "campaign", "minimize"])
def test_snapshot_verification_cli_propagates_to_all_modes(command, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_candidate_factory", lambda args: _TransientDrift)
    args = [command, "--verify-snapshots"]
    if command != "campaign":
        trace = tmp_path / "trace.jsonl"
        trace.write_text(
            "".join(
                json.dumps(event.to_dict()) + "\n" for event in generate_book_replay_trace(0, 4)
            )
        )
        args.append(str(trace))
    if command == "minimize":
        args.extend(["--events-output", str(tmp_path / "reduced.jsonl")])
    report_path = tmp_path / "report.json"
    assert cli.main([*args, "--output", str(report_path), "--candidate", "fixture"]) == 2
    report = json.loads(report_path.read_text())
    if command == "minimize":
        report = report["book_replay_report"]
    assert report["verify_snapshots"] is True


def test_verify_snapshots_with_real_stdio_adapter(tmp_path, capsys):
    example = Path(__file__).parents[1] / "examples" / "book_replay_adapter.py"
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "".join(json.dumps(event.to_dict()) + "\n" for event in generate_book_replay_trace(0, 20))
    )
    assert (
        cli.main(
            ["run", str(trace), "--verify-snapshots", "--candidate", sys.executable, str(example)]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["conformant"]


def test_invalid_snapshot_mode_is_rejected_before_starting_an_adapter():
    with pytest.raises(BookReplayError, match="verify_snapshots"):
        run_book_replay([], lambda config: pytest.fail("started adapter"), verify_snapshots=1)
