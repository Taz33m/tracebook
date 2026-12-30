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
