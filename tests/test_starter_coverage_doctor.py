import json
from types import SimpleNamespace

import pytest

from integrations.starter_coverage.controls import Control
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold import checks, doctor
from tracebook.scaffold.project import publish


def test_default_checks_and_name_listing_never_build_the_extra_cases(tmp_path, monkeypatch):
    root = publish(tmp_path / "old", checks.fixtures())
    monkeypatch.setattr(
        checks, "extended_cases", lambda: pytest.fail("constructed extended traces")
    )
    names = doctor.check_names()
    assert len(names) == len(set(names)) == 21
    assert names[11:] == checks.extended_names()
    result = doctor.diagnose(root, ReferenceEngineAdapter)
    assert result["passed"] == 11 and result["skipped"] == [] and "extended" not in result


def test_extra_case_requires_opt_in_before_launch(tmp_path):
    root = publish(tmp_path / "starter", checks.fixtures(extended=True))

    def fail(config):
        pytest.fail("started an engine")

    with pytest.raises(ValueError, match="--extended --only market-clear"):
        doctor.diagnose(root, fail, only=("limit", "market-clear"))
    with pytest.raises(ValueError, match="unknown starter check"):
        doctor.diagnose(root, fail, only=("unknown",), extended=True)


def test_extended_diagnosis_selects_in_manifest_order_with_no_duplicate_sessions(tmp_path):
    root = publish(tmp_path / "starter", checks.fixtures(extended=True))
    calls = []

    def start(config):
        calls.append(config)
        return ReferenceEngineAdapter(config)

    report = doctor.diagnose(root, start, extended=True)
    assert report["extended"] is True and report["passed"] == len(calls) == 21
    assert [row["name"] for row in report["checks"]] == list(doctor.check_names())
    assert not report["skipped"]
    assert "21/21 extended starter checks" in doctor.render(report)
    calls.clear()
    report = doctor.diagnose(root, start, only=("exact-id", "limit", "exact-id"), extended=True)
    assert [row["name"] for row in report["checks"]] == ["limit", "exact-id"]
    assert len(calls) == 2 and len(report["skipped"]) == 19


def test_optional_diagnosis_provides_a_runnable_focused_selector(tmp_path, capsys):
    root = publish(tmp_path / "starter", checks.fixtures(extended=True))
    args = SimpleNamespace(project=root, only=["exact-id"], extended=True, json=False)

    def loses_precision(config):
        return Control(config, ReferenceEngineAdapter, "binary64-id")

    assert doctor.run(args, loses_precision) == 1
    text = capsys.readouterr().out
    assert "checks/extended/exact-id.jsonl  (--extended --only exact-id)" in text
    assert "expected 9007199254740993  observed 9007199254740992" in text
    args.json = True
    assert doctor.run(args, loses_precision) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["extended"] and report["different"] == 1 and len(report["skipped"]) == 20


def test_legacy_starter_can_run_extended_cases_from_a_clean_sibling_without_writes(tmp_path):
    older = publish(tmp_path / "project", {**checks.fixtures(), "engine.go": b"edited binding"})
    local = older / "checks/extended/exact-id.jsonl"
    local.parent.mkdir()
    local.write_text("custom inputs")

    def captured():
        return {p: p.read_bytes() for p in older.rglob("*") if p.is_file()}

    before = captured()
    assert doctor.diagnose(older, ReferenceEngineAdapter)["passed"] == 11
    with pytest.raises(ValueError) as error:
        doctor.diagnose(older, lambda cfg: pytest.fail("launched before validation"), extended=True)
    text = str(error.value)
    assert "Edited  checks/extended/exact-id.jsonl" in text
    assert "checks/extended/market-clear.jsonl" in text
    assert "existing --candidate" in text
    sibling = publish(tmp_path / "fresh", checks.fixtures(extended=True))
    assert doctor.diagnose(sibling, ReferenceEngineAdapter, extended=True)["passed"] == 21
    assert captured() == before


def test_only_preflights_selected_inputs_even_when_the_optional_directory_is_incomplete(tmp_path):
    included = "checks/extended/market-clear.jsonl"
    root = publish(tmp_path / "handoff", {included: checks.fixtures(extended=True)[included]})
    report = doctor.diagnose(root, ReferenceEngineAdapter, only=("market-clear",), extended=True)
    assert report["passed"] == 1 and len(report["skipped"]) == 20
    with pytest.raises(ValueError, match=r"checks/limit.jsonl"):
        doctor.diagnose(root, ReferenceEngineAdapter, extended=True)
