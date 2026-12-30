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
    assert result["passed"] == 5 and result["errors"] == 1
    by_name = {item["name"]: item for item in result["checks"]}
    assert by_name["replace"]["status"] == "error"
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
    assert len(report["checks"]) == report["passed"] == 7
    assert main(["doctor", str(project), "--candidate", str(project / "missing")]) == 2
    err = capsys.readouterr().out
    assert "0/7" in err and "missing" in err
