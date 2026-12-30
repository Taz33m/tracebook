from dataclasses import replace

import pytest

from integrations.starter_coverage.controls import BINDING, CLEAN, EXCLUDED, RUNTIME
from integrations.starter_coverage.study import measure
from tracebook.conformance import run_conformance
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold.checks import cases


def test_observe_the_original_blind_spots_before_designing_new_cases():
    report = measure(cases(), ReferenceEngineAdapter)
    assert len(report["cases"]) == 11
    assert report["binding"]["detected"] == [
        "opposite-side",
        "missing-owner",
        "sort-by-source",
        "incoming-price",
        "reverse-fills",
        "cancel-missing-applied",
        "reduce-as-replace",
    ]
    assert report["binding"]["total"] == len(BINDING) == 27
    assert len(report["binding"]["escaped"]) == 20
    assert report["runtime"]["detected"] == list(RUNTIME)
    assert not report["runtime"]["escaped"]
    assert all(not report["evidence"][key] for key in EXCLUDED)
    assert CLEAN not in report["evidence"]
    assert report["evidence"]["incoming-price"]["cross-buy"] == {
        "event": 2,
        "path": "$.observation.trades[0].price",
        "category": "trades",
    }


def test_a_failing_positive_control_invalidates_the_measurement():
    class Empty(ReferenceEngineAdapter):
        def snapshot(self):
            from tracebook.conformance.model import BookState

            return BookState()

    with pytest.raises(ValueError, match="unclean baseline for limit"):
        measure(cases()[:1], Empty)


def test_prevent_unrelated_failures_from_improving_control_counts():
    counter = iter(range(100))

    def changing(config):
        return ReferenceEngineAdapter(config, engine_version="2" if next(counter) > 1 else "1")

    with pytest.raises(ValueError, match="engine identity changed"):
        measure(cases()[:1], changing)


def test_no_empty_or_duplicated_case_results():
    for bad in ((), cases()[:1] * 2, (replace(cases()[0], events=()),)):
        with pytest.raises(ValueError, match="distinct cases"):
            measure(bad, ReferenceEngineAdapter)


def test_independent_workloads_activate_every_semantic_control():
    from integrations.starter_coverage.holdout import challenges

    held_out = challenges()
    assert {c.name for c in held_out} == {
        "amend",
        "depth",
        "downsize",
        "markets",
        "rejected",
        "time",
    }
    assert not {e.symbol for c in held_out for e in c.events} & {
        e.symbol for c in cases(extended=True) for e in c.events
    }
    report = measure(held_out, ReferenceEngineAdapter)
    assert not report["binding"]["escaped"]
    assert not report["runtime"]["escaped"]


def test_score_extended_checks_without_granting_credit_for_independent_challenges():
    from integrations.starter_coverage.study import compare_sets

    report = compare_sets(ReferenceEngineAdapter)
    groups = report["groups"]
    standard, extended, held_out = (groups[k] for k in ("default", "extended", "holdout"))
    assert standard["events"] == 30 and extended["events"] == 61
    assert len(standard["cases"]) == 11 and len(extended["cases"]) == 21
    assert extended["cases"][:11] == standard["cases"]
    assert set(held_out["cases"]).isdisjoint(extended["cases"])
    assert len(report["canonical_trace_sha256"]) == 27
    from integrations.starter_coverage.holdout import challenges

    for case in (*cases(extended=True), *challenges()):
        result = run_conformance(case.events, ReferenceEngineAdapter)
        assert report["canonical_trace_sha256"][case.name] == result.trace_hash
    assert len(standard["binding"]["detected"]) == 7
    assert extended["binding"]["escaped"] == ["three-level-cap"]
    assert held_out["binding"]["escaped"] == []
    assert report["evidence"]["three-level-cap"]["depth"]["event"] == 4
    assert all(group["runtime"]["escaped"] == [] for group in groups.values())

    # Each opt-in case has a distinct witness that would escape if it were dropped.
    for name in extended["cases"][11:]:
        assert any(
            report["evidence"][fault].keys() & set(extended["cases"]) == {name} for fault in BINDING
        ), name


def test_cli_distinguishes_simulated_evidence_and_has_no_partial_success(monkeypatch, capsys):
    import json
    from integrations.starter_coverage import __main__ as cli

    assert cli.main(["--simulate", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["simulation"] is True
    assert result["artifact_type"] == "tracebook.starter.control_study"
    assert result["groups"]["extended"]["binding"]["escaped"] == ["three-level-cap"]
    assert result["evidence"]["three-level-cap"]["depth"]["event"] == 4

    def cannot_build():
        raise OSError("Go unavailable")

    monkeypatch.setattr(cli, "native_engine", cannot_build)
    assert cli.main(["--json"]) == 2
    failed = capsys.readouterr()
    assert not failed.out and "Go unavailable" in failed.err


def test_do_not_credit_expected_runtime_error_if_shutdown_also_failed(monkeypatch):
    from integrations.starter_coverage.controls import Control

    close = Control.close

    def fails_on_duplicate(control):
        close(control)
        if control.fault == "duplicate-resting-row":
            raise RuntimeError("shutdown broke")

    monkeypatch.setattr(Control, "close", fails_on_duplicate)
    with pytest.raises(ValueError, match="unexpected runtime result.*shutdown broke"):
        measure(cases()[:1], ReferenceEngineAdapter)


def test_incomplete_checkout_cannot_silently_reduce_the_challenge_set(tmp_path, monkeypatch):
    from integrations.starter_coverage import holdout

    (tmp_path / "unrelated.jsonl").write_bytes(cases()[0].encode())
    monkeypatch.setattr(holdout, "_ROOT", tmp_path)
    with pytest.raises(ValueError, match="Event file not found.*amend.jsonl"):
        holdout.challenges()


def test_public_first_witness_table_covers_each_translation_fault_once():
    from pathlib import Path

    from integrations.starter_coverage.study import compare_sets

    report = compare_sets(ReferenceEngineAdapter)
    first: dict[str, list[str]] = {}
    for fault in BINDING:
        name = next(iter(report["evidence"][fault]))
        first.setdefault(name, []).append(f"`{fault}`")
    guide = Path(__file__).resolve().parents[1] / "docs" / "starter-coverage.md"
    text = guide.read_text(encoding="utf-8").split("| First witness |", 1)[1]
    rows = text.split("\n\n", 1)[0].splitlines()[2:]
    assert sorted(rows) == sorted(f"| `{k}` | {', '.join(v)} |" for k, v in first.items())
