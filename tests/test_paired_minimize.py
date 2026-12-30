"""A smaller failure must still separate the two adapter revisions."""

import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tracebook.conformance import BookState, ConformanceError, ReferenceEngineAdapter
from tracebook.conformance.cli import main
from tracebook.conformance.compare import run_conformance
from tracebook.conformance.minimize import minimize_failing_trace
from tracebook.conformance.model import trace_sha256
from tracebook.events import MarketEvent


def orders(*ids):
    return tuple(
        MarketEvent.from_mapping(
            dict(op="new", symbol="X", order_id=i, price=100, side="BUY", quantity=1)
        )
        for i in ids
    )


class SharedDrift(ReferenceEngineAdapter):
    """Removing #1 exposes drift on #3 even in the control."""

    affected = False
    prerequisite = False
    masked = False
    hide = False

    def apply(self, event, index):
        observation = super().apply(event, index)
        if event.order_id == 1:
            self.masked = True
        if event.order_id == 2:
            self.prerequisite = True
        self.hide = (event.order_id == 3 and not self.masked) or (
            event.order_id == 4 and self.affected and self.prerequisite
        )
        if self.hide:
            return replace(observation, state_hash=BookState().digest(), resting_order_count=0)
        return observation

    def snapshot(self):
        return BookState() if self.hide else super().snapshot()


class Affected(SharedDrift):
    affected = True


def test_paired_reduction_rejects_a_smaller_shared_failure():
    events = orders(1, 2, 3, 4)
    baseline = minimize_failing_trace(events, Affected)
    assert baseline.events == orders(3)
    assert not run_conformance(baseline.events, SharedDrift).conformant
    assert "control" not in baseline.to_dict()
    result = minimize_failing_trace(events, Affected, control_factory=SharedDrift)
    assert result.events == orders(2, 4) and result.one_minimal
    assert result.control.rejected > 0
    assert result.control.reduced.trace_hash == result.report.trace_hash
    assert result.control.reduced.conformant
    assert result.control.original.trace_hash == trace_sha256(events)
    assert result.control.runs <= result.runs + 1


def test_prefix_and_control_are_both_verified_with_no_trial_budget():
    events = orders(1, 2, 3, 4, 5)
    result = minimize_failing_trace(events, Affected, max_runs=1, control_factory=SharedDrift)
    assert result.runs == 1 and result.control.runs == 2
    assert result.budget_exhausted and not result.one_minimal
    assert result.control.original.event_count == 5
    assert result.control.reduced.event_count == 4
    assert result.control.reduced.trace_hash == trace_sha256(result.events)


def test_control_must_pass_and_keep_a_stable_identity():
    events = orders(1, 2, 3, 4)
    with pytest.raises(ConformanceError, match="original trace"):
        minimize_failing_trace(events, Affected, control_factory=Affected)
    names = iter(["first", "second"])

    def changing(config):
        return ReferenceEngineAdapter(config, engine_name=next(names))

    with pytest.raises(ConformanceError, match="control engine metadata changed"):
        minimize_failing_trace(events, Affected, control_factory=changing)


def test_operational_errors_on_either_side_abort():
    class Broken(ReferenceEngineAdapter):
        def apply(self, event, index):
            raise RuntimeError("unavailable")

    events = orders(1, 2, 3, 4)
    with pytest.raises(ConformanceError, match="semantic failure"):
        minimize_failing_trace(events, Broken, control_factory=SharedDrift)
    adapters = iter([SharedDrift, Broken])
    with pytest.raises(ConformanceError, match="control adapter failed"):
        minimize_failing_trace(
            events, Affected, control_factory=lambda config: next(adapters)(config)
        )


def test_cli_paired_evidence_and_input_rejection(tmp_path):
    root = Path(__file__).resolve().parents[1]
    trace = tmp_path / "source.jsonl"
    trace.write_text("".join(json.dumps(e.to_dict()) + "\n" for e in orders(1, 77, 8)))
    output = tmp_path / "report.json"
    reduced = tmp_path / "pair.jsonl"
    candidate = [sys.executable, str(root / "tests/fixtures/faulty_conformance_adapter.py")]
    args = [
        "minimize",
        str(trace),
        "--output",
        str(output),
        "--events-output",
        str(reduced),
        "--control-cmd",
    ]
    for value in ["  ", shlex.join(candidate)]:
        assert main(args + [value, "--candidate", *candidate]) == 2
        assert not output.exists() and not reduced.exists()
    control = shlex.join([sys.executable, str(root / "examples/conformance_adapter.py")])
    assert main(args + [control, "--candidate", *candidate]) == 0
    report = json.loads(output.read_text())
    assert report["control"]["reduced"]["conformant"]
    assert report["control"]["reduced"]["trace"]["sha256"] == report["minimized_trace_sha256"]
    assert json.loads(reduced.read_text())["order_id"] == 77


def test_machine_readable_stdout_survives_junit_and_control_summary(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    trace = tmp_path / "source.jsonl"
    trace.write_text("".join(json.dumps(e.to_dict()) + "\n" for e in orders(1, 77, 8)))
    opts = [
        "--junit-output",
        str(tmp_path / "result.xml"),
        "--candidate",
        sys.executable,
        str(root / "tests/fixtures/faulty_conformance_adapter.py"),
    ]
    assert main(["run", str(trace), *opts]) == 1
    assert json.loads(capsys.readouterr().out)["divergence"]["event_index"] == 2
    control = shlex.join([sys.executable, str(root / "examples/conformance_adapter.py")])
    assert (
        main(
            [
                "minimize",
                str(trace),
                "--events-output",
                str(tmp_path / "reduced.jsonl"),
                "--max-runs",
                "1",
                "--control-cmd",
                control,
                *opts,
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["budget_exhausted"]
    assert "3 → 2 events" in captured.err
    assert "2 control runs" in captured.err and "budget exhausted" in captured.err


def test_recheck_recomputes_identity_budget_and_veto_counts(tmp_path):
    from tracebook.conformance.verify_reduction import verify_reduction

    events = orders(1, 2, 3, 4)
    result = minimize_failing_trace(events, Affected, control_factory=SharedDrift)
    proof = tmp_path / "paired.json"
    data = result.to_dict()
    proof.write_text(json.dumps(data))

    def verify(**kwargs):
        return verify_reduction(events, result.events, proof, Affected, SharedDrift, **kwargs)

    assert verify()["verified"]
    with pytest.raises(ConformanceError, match="budget"):
        verify(max_runs=99)
    data["control"]["rejected_trials"] = False
    proof.write_text(json.dumps(data))
    assert verify()["mismatch_path"] == "$.control.rejected_trials"

    def forbidden(config):
        pytest.fail("unexpected launch")

    for source, small in (((), result.events), (events, ())):
        with pytest.raises(ConformanceError, match="trace does not match"):
            verify_reduction(source, small, proof, forbidden, forbidden)


def test_deletion_audit_checks_both_directions_of_separation(tmp_path):
    from tracebook.conformance.verify_reduction import verify_reduction

    class Reverse(SharedDrift):
        def apply(self, event, index):
            observation = super().apply(event, index)
            if index == 1 and event.order_id == 4:
                self.hide = True
                return replace(observation, state_hash=BookState().digest(), resting_order_count=0)
            return observation

    events = orders(2, 4)
    result = minimize_failing_trace(events, Affected, control_factory=Reverse)
    assert result.one_minimal and result.events == events
    proof = tmp_path / "pair.json"
    proof.write_text(json.dumps(result.to_dict()))
    observed = verify_reduction(events, events, proof, Affected, Reverse, audit_deletions=True)
    assert observed["verified"]
    audit = observed["deletion_audit"]
    assert not audit["one_minimal_for_any_difference"]
    (survivor,) = audit["separating_deletions"]
    assert survivor["removed_event"] == 1 and survivor["failing_side"] == "control"
    assert survivor["trace_sha256"] == trace_sha256(orders(4))
    drift = run_conformance(orders(4), Reverse).divergence
    assert (survivor["category"], survivor["path"]) == (drift.category, drift.path)


def test_deletion_audit_reports_separating_trials_even_for_exhausted_budget(tmp_path):
    from tracebook.conformance.verify_reduction import verify_reduction

    events = orders(1, 2, 3, 4)
    result = minimize_failing_trace(events, Affected, max_runs=1, control_factory=SharedDrift)
    proof = tmp_path / "partial.json"
    proof.write_text(json.dumps(result.to_dict()))
    with pytest.raises(ConformanceError, match="deletion audit exceeds"):
        verify_reduction(events, events, proof, Affected, SharedDrift, 1, audit_deletions=True)
    observed = verify_reduction(events, events, proof, Affected, SharedDrift, audit_deletions=True)
    assert observed["verified"]
    audit = observed["deletion_audit"]
    assert audit["checked"] == 4 and not audit["one_minimal_for_any_difference"]
    assert audit["separating_deletions"][0]["failing_side"] == "candidate"
    assert [s["removed_event"] for s in audit["separating_deletions"]] == [3]
    assert audit["separating_deletions"][0]["trace_sha256"] == trace_sha256(orders(1, 2, 4))


def test_investigation_publishes_a_matching_pair_without_overwriting(tmp_path):
    from tracebook.conformance import ConformanceConfig
    from tracebook.conformance.investigate import investigate

    destination = tmp_path / "review"
    events = orders(1, 2, 3, 4)
    info = investigate(events, ConformanceConfig(), Affected, SharedDrift, destination, 100)
    assert info["verification"]["verified"]
    assert info["verification"]["deletion_audit"]["checked"] == 2
    files = {p.name for p in destination.iterdir()}
    assert files == {
        "candidate.json",
        "candidate.md",
        "control.json",
        "control.md",
        "original.jsonl",
        "reduced.jsonl",
        "proof.json",
        "verification.json",
    }
    failed = json.loads((destination / "candidate.json").read_text())
    passing = json.loads((destination / "control.json").read_text())
    assert failed["trace"] == passing["trace"] == info["verification"]["reduced_trace_sha256"]
    assert failed["failure"]["index"] == 2 and passing["failure"] is None
    with pytest.raises(ConformanceError, match="new directory"):
        investigate(events, ConformanceConfig(), Affected, SharedDrift, destination, 100)


def test_investigation_does_not_publish_a_drifting_capture(tmp_path):
    from tracebook.conformance import ConformanceConfig
    from tracebook.conformance.investigate import investigate

    adapters = iter([Affected, Affected, SharedDrift])
    destination = tmp_path / "review"
    with pytest.raises(ConformanceError, match="candidate replay changed"):
        investigate(
            orders(1, 2, 3, 4),
            ConformanceConfig(),
            lambda c: next(adapters)(c),
            SharedDrift,
            destination,
            1,
        )
    assert not destination.exists()


def test_investigation_publication_failure_leaves_no_partial_bundle(tmp_path, monkeypatch):
    from tracebook.conformance import ConformanceConfig
    from tracebook.conformance.investigate import investigate

    destination = tmp_path / "reports" / "review"

    def fail_publish(source, target, parent_fd):
        assert source.parent == target.parent == destination.parent
        assert not target.exists()
        assert len(list(source.iterdir())) == 8
        raise OSError("publication failed")

    with monkeypatch.context() as patch:
        patch.setattr("tracebook.conformance.investigate.publish_directory", fail_publish)
        with pytest.raises(OSError, match="publication failed"):
            investigate(orders(2, 4), ConformanceConfig(), Affected, SharedDrift, destination, 100)
    assert not list(destination.parent.iterdir())
    investigate(orders(2, 4), ConformanceConfig(), Affected, SharedDrift, destination, 100)
    assert len(list(destination.iterdir())) == 8
