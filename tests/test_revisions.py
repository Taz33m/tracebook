"""A passing count alone cannot establish that no new cases failed."""

from dataclasses import replace

import pytest

from tracebook.conformance import ConformanceError, Outcome, ReferenceEngineAdapter
from tracebook.conformance.revisions import RevisionCase, compare_case, compare_revisions
from tracebook.events import MarketEvent


def trace(name, *ids):
    return RevisionCase(
        name,
        tuple(
            MarketEvent.from_mapping(
                dict(op="new", symbol="X", order_id=i, price=100, side="BUY", quantity=1)
            )
            for i in ids
        ),
    )


def rejects(target):
    class Adapter(ReferenceEngineAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            if event.order_id == target:
                return replace(observation, outcome=Outcome("rejected", "INVALID_ORDER"))
            return observation

    return Adapter


@pytest.mark.parametrize(
    "before,after,status",
    [
        (0, 0, "pass"),
        (1, 0, "fixed"),
        (0, 1, "regression"),
        (1, 1, "same_failure"),
        (1, 2, "changed_failure"),
    ],
)
def test_both_runs_can_reach_different_first_differences(before, after, status):
    pair = compare_case(trace("two", 1, 2, 3), rejects(before), rejects(after))
    assert pair.status == status
    assert pair.baseline.report.compared_events == (before or 3)
    assert pair.candidate.report.compared_events == (after or 3)
    assert pair.to_dict()["baseline"]["trace"] == pair.to_dict()["candidate"]["trace"]


def test_shutdown_error_cannot_turn_a_disagreement_into_a_fix():
    class Broken(rejects(1)):
        def close(self):
            raise ValueError("cannot confirm finish")

    pair = compare_case(trace("one", 1), Broken, ReferenceEngineAdapter)
    assert pair.status == "unmeasured"
    assert pair.baseline.report.divergence.close_error
    assert pair.candidate.report.conformant


def test_same_path_and_trigger_can_hide_changed_evidence():
    class Other(rejects(1)):
        def apply(self, event, index):
            return replace(super().apply(event, index), state_hash="0" * 64)

    pair = compare_case(trace("state", 1), rejects(1), Other)
    assert pair.baseline.report.divergence == pair.candidate.report.divergence
    assert pair.status == "changed_failure"
    change = pair.to_dict()["failure_change"]
    assert change["path"] == "$.observation.state_hash"
    assert change["candidate"] == "0" * 64 and change["baseline"] != "0" * 64


def test_diagnostic_wording_and_version_do_not_change_semantics():
    class Wordy(rejects(1)):
        def apply(self, event, index):
            value = super().apply(event, index)
            return replace(value, outcome=replace(value.outcome, message="alternate wording"))

    pair = compare_case(trace("message", 1), rejects(1), lambda c: Wordy(c, engine_version="new"))
    assert pair.status == "same_failure"
    assert pair.to_dict()["failure_change"] is None


def test_equal_failure_counts_do_not_cancel_a_regression():
    report = compare_revisions([trace("one", 1), trace("two", 2)], rejects(1), rejects(2))
    assert report.exit_code == 1
    assert report.to_dict()["counts"] == dict(
        regression=1, fixed=1, same_failure=0, changed_failure=0, unmeasured=0
    ) | {"pass": 0}
    assert [row["status"] for row in report.to_dict()["cases"]] == ["fixed", "regression"]


def test_strict_gate_and_unmeasured_precedence():
    cases = [trace("one", 1)]
    for strict in [True, False]:
        report = compare_revisions(cases, rejects(1), rejects(1), strict=strict)
        assert report.exit_code == int(strict)

    class Broken(rejects(2)):
        def apply(self, event, index):
            if event.order_id == 1:
                raise ValueError("disconnected")
            return super().apply(event, index)

    mixed = compare_revisions([*cases, trace("two", 2)], rejects(0), Broken)
    assert mixed.exit_code == 2
    assert [p.status for p in mixed.cases] == ["unmeasured", "regression"]


def test_preflight_before_launch_and_stable_identity():
    case = trace("one", 1)

    def forbidden(_):
        pytest.fail("adapter launched before preflight")

    for bad in [[], [case, case], [case, trace("", 2)]]:
        with pytest.raises(ConformanceError):
            compare_revisions(bad, forbidden, forbidden)
    versions = iter(["old", "new"])

    def changing(c):
        return ReferenceEngineAdapter(c, engine_version=next(versions))

    with pytest.raises(ConformanceError, match="baseline engine metadata"):
        compare_revisions([case, trace("two", 2)], changing, rejects(1))


def test_repeated_run_checks_the_full_symptom_and_version():
    runs = iter([rejects(1), rejects(2)])
    with pytest.raises(ConformanceError, match="candidate changed on run 2"):
        compare_revisions([trace("both", 1, 2)], rejects(0), lambda c: next(runs)(c), repeat=2)
    for side in ("baseline", "candidate"):
        with pytest.raises(ConformanceError, match=side + " expected version"):
            compare_revisions(
                [trace("empty")], rejects(0), rejects(1), **{side + "_version": "wrong"}
            )
    with pytest.raises(ConformanceError, match="repeat"):
        compare_revisions([trace("empty")], rejects(0), rejects(1), repeat=0)
    report = compare_revisions([trace("empty")], rejects(0), rejects(1), repeat=2)
    assert report.to_dict()["runs_per_side"] == 2 and report.exit_code == 0


def peer_args(*paths):
    import sys
    import shlex
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    base = shlex.join([sys.executable, str(repo / "examples/conformance_adapter.py")])
    current = shlex.join(
        [sys.executable, str(repo / "tests/fixtures/faulty_conformance_adapter.py")]
    )
    return ["compare", *map(str, paths), "--baseline-cmd", base, "--candidate-cmd", current]


def test_compare_cli_runs_both_commands_without_polluting_json(tmp_path, capsys):
    import json
    from tracebook.conformance.cli import main

    traces = [tmp_path / "observed.jsonl", tmp_path / "clean.jsonl"]
    for path, i in zip(traces, (77, 15)):
        path.write_text(json.dumps(trace("t", i).events[0].to_dict()) + "\n")
    args = peer_args(*traces)
    assert main([*args, "--candidate-version", "1"]) == 1
    streams = capsys.readouterr()
    data = json.loads(streams.out)
    assert [c["status"] for c in data["cases"]] == ["regression", "pass"]
    assert "1 regression" in streams.err
    assert str(tmp_path) not in streams.out
    assert main([*args, "--baseline-cmd", " "]) == 2
    assert not capsys.readouterr().out
    assert main([*args, "--candidate-version", "2"]) == 2
    assert "expected version" in capsys.readouterr().err


def test_compare_uses_suite_matching_and_campaign_seed_schedule():
    from pathlib import Path
    from tracebook.conformance.cli import _build_parser
    from tracebook.conformance.revision_cli import workload_from_args
    from tracebook.conformance.campaign import run_campaign

    def parse(*argv):
        return workload_from_args(_build_parser().parse_args(peer_args() + list(argv)))

    suite_path = str(Path(__file__).resolve().parents[1] / "src/tracebook/conformance/fixtures/v2")
    cases, source = parse("--suite", suite_path)
    assert len(cases) == 9 and source["suite_id"] == "tracebook-conformance-v2"
    assert {c.config.matching_algorithm for c in cases} == {"fifo", "pro_rata"}
    cases, source = parse(
        "--profile", "fifo-decimal-v1", "--count", "2", "--events-per-trace", "20", "--seed", "42"
    )
    assert source["seed"] == 42 and source["generator_version"] == 2
    campaign = run_campaign(
        ReferenceEngineAdapter, profile="fifo-decimal-v1", seed=42, traces=2, events_per_trace=20
    )
    results = compare_revisions(cases, ReferenceEngineAdapter, ReferenceEngineAdapter)
    assert [pair.baseline.report.trace_hash for pair in results.cases] == [
        row.report.trace_hash for row in campaign.traces
    ]
    for bad in [
        [],
        ["--profile", "fifo-decimal-v1"],
        ["a", "--suite", suite_path],
        ["--suite", suite_path, "--algorithm", "fifo"],
        ["a", "--count", "2"],
    ]:
        with pytest.raises(ConformanceError):
            parse(*bad)


def test_comparison_output_keeps_original_events_and_independent_viewer_windows(
    tmp_path, monkeypatch
):
    import json
    from tracebook.conformance.revision_bundle import write_comparison
    from tracebook.events import load_market_events

    report = compare_revisions([trace("../../elsewhere", *range(1, 14))], rejects(1), rejects(0))
    dest = tmp_path / "review"
    data = report.to_dict()
    write_comparison(dest, report, data)
    assert json.loads((dest / "comparison.json").read_text()) == data
    root = dest / data["cases"][0]["case_id"]
    assert root == dest / "case-0001"
    assert tuple(load_market_events(root / "events.jsonl")) == report.cases[0].case.events
    left, right = [
        json.loads((root / (side + ".json")).read_text()) for side in ("baseline", "candidate")
    ]
    assert left["trace"] == right["trace"]
    assert left["failure"]["index"] == 1 and right["failure"] is None
    assert left["compared"] == 1 and right["compared"] == 13 and len(right["frames"]) == 8
    with pytest.raises(ConformanceError, match="exists"):
        write_comparison(dest, report, data)

    def fail(*args):
        raise OSError("full disk")

    monkeypatch.setattr("tracebook.conformance.revision_bundle.publish_directory", fail)
    with pytest.raises(OSError, match="full disk"):
        write_comparison(tmp_path / "retry", report, data)
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("left,right,kept", [(3, 0, (3,)), (0, 4, (4,)), (4, 2, (2, 4))])
def test_reduce_both_failures_keeps_original_trigger_positions(left, right, kept):
    from tracebook.conformance.revision_reduce import reduce_comparison

    before, after = rejects(left), rejects(right)
    original = compare_case(trace("two symptoms", 1, 2, 3, 4, 5), before, after)
    result = reduce_comparison(original, before, after, 25)
    assert result.pair.status == original.status
    assert result.retained == kept and result.one_minimal
    assert tuple(e.order_id for e in result.pair.case.events) == kept
    assert result.to_dict()["verified"]


def test_reduction_budget_and_verification_do_not_accept_unstable_builds():
    from tracebook.conformance.revision_reduce import reduce_comparison

    pair = compare_case(trace("trial", 1, 2, 3, 4), rejects(0), rejects(3))
    result = reduce_comparison(pair, rejects(0), rejects(3), 1)
    assert result.trials == 1 and not result.one_minimal
    unstable = iter([rejects(3), rejects(0)])
    with pytest.raises(ConformanceError, match="reduction verification"):
        reduce_comparison(pair, rejects(0), lambda c: next(unstable)(c), 1)
    with pytest.raises(ConformanceError, match="baseline metadata"):
        reduce_comparison(
            pair, lambda c: ReferenceEngineAdapter(c, engine_name="changed"), rejects(3), 1
        )


def test_cli_reduces_changes_exports_two_rechecked_captures_and_preserves_roles(tmp_path, capsys):
    import json
    from tracebook.conformance.cli import main

    source = tmp_path / "orders.jsonl"
    source.write_text(
        "".join(json.dumps(e.to_dict()) + "\n" for e in trace("case", 12, 77, 23).events)
    )
    dest = tmp_path / "results"
    args = [*peer_args(source), "--output-dir", str(dest), "--reduce-trials", "20"]
    assert main(args) == 1
    data = json.loads(capsys.readouterr().out)
    assert data == json.loads((dest / "comparison.json").read_text())
    result = data["cases"][0]["reduction"]
    # Removing the earlier resting order would change the observed queue sizes from
    # two versus one to one versus zero, even though the same order disappears.
    assert result["retained_positions"] == [1, 2] and result["one_minimal"]
    difference = result["comparison"]["candidate"]["divergence"]
    assert (difference["reference"], difference["candidate"]) == (2, 1)
    output = dest / "case-0001" / "reduced"
    assert [
        json.loads(line)["order_id"] for line in (output / "events.jsonl").read_text().splitlines()
    ] == [12, 77]
    for role in ("candidate", "baseline"):
        replay = json.loads((output / (role + ".json")).read_text())
        assert bool(replay["failure"]) == (role == "candidate")
        assert replay["trace"] == result["comparison"][role]["trace"]["sha256"]
    assert main(args) == 2
    assert "already exists" in capsys.readouterr().err


def test_cli_verify_rebuilds_the_pass_and_rejects_replay_tampering(tmp_path, capsys):
    import json
    from tracebook.conformance.cli import main

    trace_path = tmp_path / "pass.jsonl"
    trace_path.write_text(json.dumps(trace("test", 9).events[0].to_dict()) + "\n")
    dest = tmp_path / "report"
    args = peer_args(trace_path)
    assert main(args + ["--output-dir", str(dest)]) == 0
    capsys.readouterr()
    verify = args + ["--verify", str(dest)]
    assert main(verify) == 0
    assert "match the fresh runs" in capsys.readouterr().err
    replay = dest / "case-0001" / "baseline.json"
    replay.write_bytes(replay.read_bytes().replace(b'"X"', b'"Y"'))
    assert main(verify) == 2
    streams = capsys.readouterr()
    assert "baseline.json" in streams.err and not streams.out


def test_rebuild_checks_extra_missing_symlink_and_reduced_evidence(tmp_path):
    from tracebook.conformance.revision_bundle import write_comparison, verify_comparison
    from tracebook.conformance.revision_reduce import reduce_comparison

    report = compare_revisions([trace("changed", 1, 2, 3)], rejects(1), rejects(2))
    reduced = reduce_comparison(report.cases[0], rejects(1), rejects(2), 20)
    dest = tmp_path / "review"
    args = (dest, report, report.to_dict(), {"case-0001": reduced})
    write_comparison(*args)
    verify_comparison(*args)
    extra = dest / "extra"
    extra.write_bytes(b"")
    with pytest.raises(ConformanceError, match="extra"):
        verify_comparison(*args)
    extra.unlink()
    replay = dest / "case-0001" / "reduced" / "candidate.json"
    copy = tmp_path / "copy"
    replay.rename(copy)
    with pytest.raises(ConformanceError, match="candidate.json"):
        verify_comparison(*args)
    replay.symlink_to(copy)
    with pytest.raises(ConformanceError, match="candidate.json"):
        verify_comparison(*args)


def test_ci_report_keeps_strictness_and_adapter_errors_separate():
    from xml.etree import ElementTree as ET
    from tracebook.conformance.revision_summary import junit, markdown

    class Broken(rejects(2)):
        def apply(self, event, index):
            if event.order_id == 3:
                raise ValueError("unavailable")
            return super().apply(event, index)

    cases = [trace("pass", 4), trace("new", 2), trace("old", 1), trace("</td><script>\n\x03", 3)]
    report = compare_revisions(cases, rejects(1), Broken)
    suite = ET.fromstring(junit(report))
    assert suite.attrib["failures"] == suite.attrib["errors"] == "1"
    assert suite.find("testcase/failure").get("type") == "regression"
    assert suite.find("testcase/error").get("type") == "unmeasured"
    review = markdown(report, report.to_dict())
    assert "Comparison incomplete" in review and "<script>" not in review
    assert "case-0004/candidate.json" in review
    inherited = compare_revisions(cases, rejects(1), rejects(1))
    assert ET.fromstring(junit(inherited)).get("failures") == "0"
    assert ET.fromstring(junit(replace(inherited, strict=True))).get("failures") == "1"


def test_case_labels_keep_unicode_quotes_and_backslashes_in_review_and_junit():
    from xml.etree import ElementTree as ET
    from tracebook.conformance.revision_summary import junit, markdown

    name = '逆指値 "Δ" & <orders> ' + chr(92) + "replay"
    bad = chr(0) + chr(0xD800) + chr(0xFFFF)
    data = compare_revisions([trace(name, 1), trace(bad, 2)], rejects(0), rejects(1))
    normal, escaped = ET.fromstring(junit(data)).findall("testcase")
    assert normal.get("name") == name
    assert escaped.get("name") == r"\u0000\ud800\uffff"
    report = markdown(data, data.to_dict())
    assert "逆指値 &quot;Δ&quot; &amp; &lt;orders&gt; " + chr(92) + "replay" in report
