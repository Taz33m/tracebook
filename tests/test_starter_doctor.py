import pytest

from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.doctor import diagnose
from tracebook.scaffold.project import publish


def test_preflight_checks_all_fixtures_before_starting_a_candidate(tmp_path):
    project = publish(tmp_path / "adapter", fixtures())
    (project / "checks/clear.jsonl").write_text("")
    with pytest.raises(ValueError, match="clear.jsonl"):
        diagnose(project, lambda config: pytest.fail("launched candidate"))


def test_fresh_engines_and_independent_diagnostics_after_failures(tmp_path):
    class Fake(ReferenceEngineAdapter):
        def execute(self, event, index):
            if event.op == "replace":
                raise RuntimeError("implement native replace")
            if event.op == "reduce":
                return super().execute(event.from_mapping(dict(event.to_dict(), quantity=2)), index)
            return super().execute(event, index)

    result = diagnose(publish(tmp_path / "adapter", fixtures()), Fake)
    assert result["passed"] == 8 and result["errors"] == 2
    by_name = {item["name"]: item for item in result["checks"]}
    assert by_name["replace"]["status"] == by_name["cross-replace"]["status"] == "error"
    assert by_name["reduce"]["status"] == "different"
    assert by_name["reduce"]["divergence"]["event_index"] == 3
    assert by_name["clear"]["status"] == "pass"


def test_doctor_runs_a_real_peer_and_distinguishes_setup_errors(tmp_path, capsys):
    import json
    import sys
    from pathlib import Path
    from tracebook.conformance.cli import main

    project = publish(tmp_path / "adapter", fixtures())
    peer = Path(__file__).parents[1] / "examples/conformance_adapter.py"
    args = ["doctor", str(project), "--json", "--candidate"]
    assert main([*args, sys.executable, str(peer)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["checks"]) == report["passed"] == 11
    assert main(["doctor", str(project), "--candidate", str(project / "missing")]) == 2
    err = capsys.readouterr().out
    assert "0/11" in err and "missing" in err


def test_focus_on_one_translation_without_claiming_full_coverage(tmp_path):
    peer = publish(tmp_path / "test", fixtures())
    calls = []

    def logged(config):
        calls.append(config)
        return ReferenceEngineAdapter(config)

    result = diagnose(peer, logged, only=("replace", "replace", "tick-grid"))
    assert len(calls) == 2 and result["passed"] == 2
    assert [r["name"] for r in result["checks"]] == ["replace", "tick-grid"]
    assert len(result["skipped"]) == 9 and "limit" in result["skipped"]
    with pytest.raises(ValueError, match="unknown"):
        diagnose(peer, logged, only=("unknown",))


def test_changing_native_engine_cannot_collect_a_passing_diagnosis(tmp_path):
    peer = publish(tmp_path / "test", fixtures())
    versions = iter(["1.0", "2.0"])
    result = diagnose(
        peer,
        lambda cfg: ReferenceEngineAdapter(cfg, engine_version=next(versions)),
        only=("fifo", "reduce"),
    )
    assert result["passed"] == result["errors"] == 1
    assert "identity changed" in result["checks"][1]["error"]
    assert result["engine"]["version"] == "1.0"
    assert result["checks"][1]["engine"]["version"] == "2.0"


def test_repeated_first_error_is_shown_once_with_all_affected_checks(tmp_path):
    from tracebook.scaffold.doctor import render

    def unavailable(config):
        raise ValueError("missing native engine")

    report = diagnose(publish(tmp_path / "example", fixtures()), unavailable)
    assert report["errors"] == 11
    assert all(c["error"] == "missing native engine" for c in report["checks"])
    summary = render(report)
    assert summary.count("missing native engine") == 1
    assert "11 checks stopped" in summary and "cancel" in summary and "tick-grid" in summary


def test_factory_errors_do_not_mask_later_checks_or_swallow_interrupts(tmp_path):
    root = publish(tmp_path / "starter", fixtures())
    failures = iter([TypeError("bad engine configuration"), None, KeyboardInterrupt()])

    def make_engine(config):
        if failure := next(failures):
            raise failure
        return ReferenceEngineAdapter(config)

    result = diagnose(root, make_engine, only=("limit", "fifo"))
    assert result["errors"] == result["passed"] == 1
    assert result["checks"][0]["error"] == "bad engine configuration"
    with pytest.raises(KeyboardInterrupt):
        diagnose(root, make_engine, only=("fifo",))
