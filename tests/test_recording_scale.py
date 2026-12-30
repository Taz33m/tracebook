"""Scale trials check behavior and output identity, never machine-dependent timings."""

import hashlib
import json

import pytest

from integrations.recording_trials.workloads import historical, nested
from integrations.recording_trials.sessions import Session
from tracebook.events import iter_market_events
from tracebook.recording import check_recording


def test_nested_workload_preserves_all_instructions_and_large_ids(tmp_path):
    workload = nested(tmp_path, blocks=2)
    assert workload.count == 128
    summary = check_recording(
        workload.source,
        json.loads(workload.mapping.read_bytes()),
        expected=iter_market_events(workload.expected),
    )
    assert summary["events"] == workload.count
    assert summary["trace_sha256"] == workload.trace_sha256
    assert set(summary["operations"]) == {"new", "cancel", "replace", "clear", "reduce"}
    assert set(summary["order_types"]) == {"LIMIT", "MARKET", "FOK", "IOC"}
    events = list(iter_market_events(workload.expected))
    assert events[0].order_id > 2**53
    assert events[64].order_id == events[0].order_id + 10_000
    assert events[127].timestamp_ns - events[0].timestamp_ns == 127


def test_historical_workload_refuses_a_valid_but_unpinned_translation(tmp_path):
    body = b"ordtype;uid;is_buy;qty;price;timestamp\ncancel;17;;;;2019-05-23 00:00:01\n"
    session = Session("ana", len(body), hashlib.sha256(body).hexdigest())
    source = tmp_path / session.path
    source.parent.mkdir(parents=True)
    source.write_bytes(body)
    with pytest.raises(ValueError, match="differs from pinned native dispatches"):
        historical(tmp_path, tmp_path, session)


def test_miniature_scale_trial_uses_real_isolated_cli_processes(tmp_path):
    import sys

    from integrations.recording_trials.scale import _ROOT, _stage_tree, measure

    if sys.platform not in {"darwin", "linux"}:
        pytest.skip("unsupported peak RSS units")
    data = nested(tmp_path, blocks=1)
    tree = _stage_tree(_ROOT, tmp_path / "candidate")
    result = measure({"candidate": tree}, data, repeats=1)
    assert result["events"] == 64
    assert result["late_errors_verified"] == ["invalid_expected_tail", "stale_trace"]
    commands = result["commands"]
    assert set(commands) == {"inspect", "check", "check_expected", "translate_pinned"}
    assert commands["translate_pinned"]["output_sha256"] == data.trace_sha256
    for outcome in commands.values():
        [sample] = outcome["samples"]["candidate"]
        assert sample.keys() == {"wall_seconds", "peak_rss_bytes"}
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("change", ["result", "diagnostic"])
def test_changed_output_or_diagnostics_invalidate_comparison(tmp_path, monkeypatch, change):
    from integrations.recording_trials import scale

    data = nested(tmp_path, blocks=1)
    tree = tmp_path / "baseline"
    trees = {"baseline": tree, "candidate": tmp_path / "candidate"}

    def sample(directory, args, result):
        if directory == tree:
            return {}, "same", b"stable"
        if change == "diagnostic":
            return {}, "same", b"different"
        return {}, "different", b"stable"

    monkeypatch.setattr(scale, "_sample", sample)
    with pytest.raises(ValueError, match="inspect output or diagnostics differ"):
        scale.measure(trees, data, repeats=1)


def test_late_error_control_rejects_a_valid_looking_published_prefix(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    from integrations.recording_trials import scale

    data = nested(tmp_path, blocks=1)
    original = data.expected.read_bytes()

    def partial(tree, args, target):
        target.write_bytes(original)
        failure = (
            b"Conformance operation failed: cannot load --expected as a normalized replay fixture\n"
        )
        return {}, CompletedProcess(args, 2, b"123\n", failure)

    monkeypatch.setattr(scale, "_launch", partial)
    with pytest.raises(ValueError, match="failed late error control invalid_expected_tail"):
        scale._late_controls({"candidate": tmp_path}, data, [])
    assert data.expected.read_bytes() == original


def test_scale_cli_alternates_fresh_copies_and_removes_temporary_inputs(monkeypatch, capsys):
    from integrations.recording_trials import scale

    monkeypatch.setattr(scale.sys, "platform", "linux")
    monkeypatch.setattr(scale, "nested", lambda root: nested(root, blocks=1))
    staged = []

    def sample(tree, args, result):
        staged.append((tree, result.parent))
        assert (tree / "tracebook" / "conformance" / "cli.py").is_file()
        assert not list(tree.rglob("__pycache__"))
        assert (result.parent / "expected.jsonl").is_file()
        digest = args[-1] if args[0] == "translate" else "matching"
        return {}, digest, b""

    monkeypatch.setattr(scale, "_sample", sample)
    monkeypatch.setattr(scale, "_late_controls", lambda *args: [])
    args = ["--baseline", str(scale._ROOT), "--case", "nested", "--repeats", "2"]
    assert scale.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["workloads"]["nested"]["events"] == 64
    assert report["repeats"] == 2
    assert [tree.name for tree, _ in staged] == [
        "baseline",
        "candidate",
        "candidate",
        "baseline",
    ] * 4
    assert all(not tree.exists() and not root.exists() for tree, root in staged)


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        ([], "--checkout is required"),
        (["--case", "nested", "--repeats", "0"], "--repeats must be positive"),
        (["--case", "nested"], "expected a Tracebook source tree"),
    ],
)
def test_scale_cli_reports_invalid_comparisons_without_publishing_measurements(
    args, reason, tmp_path, monkeypatch, capsys
):
    from integrations.recording_trials import scale

    monkeypatch.setattr(scale.sys, "platform", "linux")
    assert scale.main(["--baseline", str(tmp_path), *args]) == 2
    out, err = capsys.readouterr()
    assert not out and reason in err
