import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from tracebook.conformance import ConformanceConfig, EngineMetadata, ReferenceEngineAdapter
from tracebook.conformance.cli import main
from tracebook.conformance.compare import run_conformance
from tracebook.conformance.replay_markdown import render_replay
from tracebook.events import MarketEvent

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = [sys.executable, str(ROOT / "examples/conformance_adapter.py")]


def test_optional_markdown_uses_the_same_run_and_preserves_json_and_junit(tmp_path):
    trace = tmp_path / "sweep.jsonl"
    events = [
        {"op": "new", "symbol": "X", "order_id": i, "side": "BUY", "price": 100, "quantity": 1}
        for i in range(1, 10)
    ]
    events.append(dict(events[0], side="SELL", order_id=10, quantity=9))
    trace.write_text("".join(json.dumps(event) + "\n" for event in events))
    report, junit, replay = (tmp_path / f for f in ("out.json", "out.xml", "nested/replay.md"))
    args = ["run", str(trace), "--output", str(report), "--junit-output", str(junit)]
    assert main(args + ["--candidate", *CANDIDATE]) == 0
    originals = report.read_bytes(), junit.read_bytes()
    assert main(args + ["--markdown-output", str(replay), "--candidate", *CANDIDATE]) == 0
    assert (report.read_bytes(), junit.read_bytes()) == originals
    rendered = replay.read_text()
    assert "**Conformant.** Compared 10 of 10 events." in rendered
    assert "Showing events 3–10" in rendered
    assert "<summary>2 ·" not in rendered and rendered.count("<summary>") == 8
    assert "<details open>\n<summary>10 · Sell 9 X LIMIT" in rendered
    assert "<td>Candidate</td><td>9</td><td>9</td><td>10</td>" in rendered
    assert json.loads(report.read_bytes())["trace"]["sha256"] in rendered
    assert str(tmp_path) not in rendered


def test_markdown_explains_a_real_comparison_mismatch_and_preserves_input(tmp_path):
    trace = tmp_path / "orders.jsonl"
    trace.write_text(
        '{"op":"new","order_id":77,"symbol":"TEST","side":"BUY","price":50,"quantity":2}\n'
        '{"op":"clear","symbol":"TEST"}\n'
    )
    output = tmp_path / "replay.md"
    command = [
        "--candidate",
        sys.executable,
        str(ROOT / "tests/fixtures/faulty_conformance_adapter.py"),
    ]
    args = ["run", str(trace), "--markdown-output"]
    assert main([*args, str(output), *command]) == 1
    rendered = output.read_text()
    assert "**First difference at event 1.** Compared 1 of 2 events." in rendered
    assert "$.state" in rendered and "<summary>2 ·" not in rendered
    original = trace.read_bytes()
    alias = tmp_path / "alias.md"
    os.link(trace, alias)
    assert main([*args, str(alias), *command]) == 2
    assert trace.read_bytes() == original
    assert (
        main(
            ["run", str(trace), "--output", str(output), "--markdown-output", str(output), *command]
        )
        == 2
    )
    assert output.read_text() == rendered


def test_unavailable_observation_and_adapter_text_are_reported_literally():
    class Broken(ReferenceEngineAdapter):
        def apply(self, event, index):
            raise RuntimeError("missing frame\n\n<b>invalid</b>")

    event = MarketEvent.from_mapping({"op": "clear", "symbol": "X"})
    steps = []
    report = run_conformance([event], Broken, ConformanceConfig(), on_step=steps.append)
    report = replace(report, candidate_engine=EngineMetadata("<b>C</b>", "1", "Test"))
    markdown = render_replay(report, steps)
    assert report.operational_failure
    assert "**Adapter error.** Candidate observation missing at event 1 of 1." in markdown
    assert "missing frame&#10;&#10;&lt;b&gt;invalid&lt;/b&gt;" in markdown
    assert "&lt;b&gt;C&lt;/b&gt;" in markdown and "<b>C</b>" not in markdown
    assert "No valid observation" in markdown
    assert len(steps) == 1 and steps[0].candidate is None


def test_empty_trace_shows_terminal_verdict_without_inventing_an_event():
    steps = []
    report = run_conformance([], ReferenceEngineAdapter, on_step=steps.append)
    rendered = render_replay(report, steps)
    assert "Compared 0 of 0 events." in rendered and "<details" not in rendered
    assert report.final_state_hash in rendered


def test_invalid_markdown_destination_preserves_primary_artifacts(tmp_path):
    trace = tmp_path / "orders.jsonl"
    trace.write_text('{"op":"clear","symbol":"X"}\n')
    report = tmp_path / "out.json"
    junit = tmp_path / "out.xml"
    assert (
        main(
            [
                "run",
                str(trace),
                "--output",
                str(report),
                "--junit-output",
                str(junit),
                "--markdown-output",
                str(tmp_path),
                "--candidate",
                *CANDIDATE,
            ]
        )
        == 2
    )
    assert json.loads(report.read_bytes())["conformant"] is True
    assert 'failures="0"' in junit.read_text()


def test_adapter_shutdown_after_a_difference_reports_both_failures():
    class FailedShutdown(ReferenceEngineAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            return replace(
                observation,
                outcome=replace(observation.outcome, status="rejected", reason="INVALID_ORDER"),
            )

        def close(self):
            raise RuntimeError("close <failed>")

    event = MarketEvent.from_mapping({"op": "clear", "symbol": "X"})
    steps = []
    report = run_conformance([event], FailedShutdown, on_step=steps.append)
    assert report.operational_failure
    rendered = render_replay(report, steps)
    assert "**First difference at event 1 and adapter shutdown failed.**" in rendered
    assert "$.observation.outcome.reason" in rendered
    assert "close &lt;failed&gt;" in rendered


def test_non_event_failures_report_stage_instead_of_event_zero():
    class FailedShutdown(ReferenceEngineAdapter):
        def close(self):
            raise RuntimeError("shutdown failed")

    class FailedSnapshot(ReferenceEngineAdapter):
        def snapshot(self):
            raise RuntimeError("snapshot failed")

    for adapter, stage in (
        (FailedShutdown, "Adapter shutdown"),
        (FailedSnapshot, "Final snapshot"),
    ):
        report = run_conformance([], adapter)
        rendered = render_replay(report, [])
        assert "**Adapter error.** Compared 0 of 0 events." in rendered
        assert "<th>Stage</th>" in rendered and f"<td>{stage}</td>" in rendered
        assert "Comparison at event" not in rendered
        assert "<details" not in rendered


def test_failed_snapshot_stage_depends_on_whether_observations_agreed():
    class SnapshotFailure(ReferenceEngineAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            self.applied = True
            return observation

        def snapshot(self):
            if getattr(self, "applied", False):
                raise RuntimeError("snapshot failed")
            return super().snapshot()

    class DriftBeforeFailure(SnapshotFailure):
        def apply(self, event, index):
            observation = super().apply(event, index)
            return replace(observation, resting_order_count=1)

    event = MarketEvent.from_mapping({"op": "clear", "symbol": "X"})
    for adapter, stage in (
        (SnapshotFailure, "Final snapshot"),
        (DriftBeforeFailure, "Snapshot after event 1"),
    ):
        steps = []
        report = run_conformance([event], adapter, on_step=steps.append)
        assert report.operational_failure
        rendered = render_replay(report, steps)
        assert f"<td>{stage}</td>" in rendered
        assert "**Adapter error.** Compared 1 of 1 events." in rendered


def test_terminal_state_difference_is_distinct_from_a_last_event_mismatch(monkeypatch):
    from tracebook.conformance import BookState

    class ChangedFinalState(ReferenceEngineAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            self.applied = True
            return observation

        def snapshot(self):
            if getattr(self, "applied", False):
                return BookState()
            return super().snapshot()

    monkeypatch.setattr("tracebook.conformance.compare.ReferenceEngineAdapter", ChangedFinalState)
    event = MarketEvent.from_mapping({"op": "clear", "symbol": "X"})
    steps = []
    report = run_conformance([event], ReferenceEngineAdapter, on_step=steps.append)
    assert steps[0].reference == steps[0].candidate
    assert report.divergence.category == "book_state"
    rendered = render_replay(report, steps)
    assert "**Final state differs.** Compared 1 of 1 events." in rendered
    assert "<td>Final snapshot</td>" in rendered
    assert "First difference at event" not in rendered
