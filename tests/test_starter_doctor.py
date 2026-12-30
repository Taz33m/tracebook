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


@pytest.mark.parametrize(
    "differences",
    [
        {"cross-buy", "cross-sell", "cross-replace"},
        {"cross-buy"},
        {"cross-sell"},
        {"cross-replace"},
    ],
)
def test_taker_price_escapes_same_price_checks_but_has_a_focused_replay(tmp_path, differences):
    from dataclasses import replace

    from tracebook.conformance.model import canonical_decimal
    from tracebook.scaffold.doctor import render

    class ReportsIncomingPrice(ReferenceEngineAdapter):
        def execute(self, event, index):
            outcome, trades = super().execute(event, index)
            if event.op == "replace":
                name = "cross-replace"
            else:
                name = "cross-" + event.side.name.lower() if event.side else ""
            if name in differences and event.price is not None:
                trades = tuple(replace(t, price=canonical_decimal(event.price)) for t in trades)
            return outcome, trades

    project = publish(tmp_path / "adapter", fixtures())
    report = diagnose(project, ReportsIncomingPrice)
    assert not report["errors"] and report["different"] == len(differences)
    assert report["passed"] == 11 - len(differences)
    failed = {row["name"] for row in report["checks"] if row["status"] == "different"}
    assert failed == differences
    summary = render(report)
    assert str(tmp_path) not in summary
    for name in differences:
        replay = diagnose(project, ReportsIncomingPrice, only=(name,))
        (row,) = replay["checks"]
        assert row["fixture"] == f"checks/{name}.jsonl"
        assert row["divergence"]["path"] == "$.observation.trades[0].price"
        assert row["divergence"]["reference"] == "100"
        assert row["divergence"]["candidate"] == ("99" if name == "cross-sell" else "101")
        assert f"checks/{name}.jsonl  (--only {name})" in summary
        assert replay["different"] == 1 and len(replay["skipped"]) == 10


def test_older_starter_needs_all_new_fixtures_before_a_full_pass(tmp_path):
    original = fixtures()
    old = {name: data for name, data in original.items() if "cross-" not in name}
    root = publish(tmp_path / "existing", {**old, "engine.go": b"my binding"})
    with pytest.raises(ValueError) as error:
        diagnose(root, lambda config: pytest.fail("started before complete preflight"))
    assert "fresh directory" in str(error.value)
    for name in ("cross-buy", "cross-sell", "cross-replace"):
        assert f"checks/{name}.jsonl" in str(error.value)
    report = diagnose(root, ReferenceEngineAdapter, only=("fifo",))
    assert report["passed"] == 1 and "cross-buy" in report["skipped"]
    for name in original.keys() - old.keys():
        (root / name).write_bytes(original[name])
    report = diagnose(root, ReferenceEngineAdapter)
    assert report["passed"] == 11 and (root / "engine.go").read_bytes() == b"my binding"


def test_edited_and_missing_prices_are_distinguished_without_repairing_user_files(tmp_path):
    root = publish(tmp_path / "adapter", fixtures())
    (root / "checks/cross-buy.jsonl").unlink()
    custom = root / "checks/cross-replace.jsonl"
    custom.write_text("custom trace")
    with pytest.raises(ValueError) as error:
        diagnose(root, lambda config: pytest.fail("started before complete preflight"))
    assert "Missing  checks/cross-buy.jsonl" in str(error.value)
    assert "Edited  checks/cross-replace.jsonl" in str(error.value)
    assert custom.read_text() == "custom trace"
