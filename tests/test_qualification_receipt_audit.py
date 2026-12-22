import hashlib
import json
import os

import pytest

from experiments.qualification_receipt_audit import main


def baseline():
    return dict(
        protocol="agent-qualification-v1",
        run_id="test-only",
        condition="baseline",
        agent="claude",
        exit_code=0,
        timed_out=False,
        timeout_seconds=7200,
        model_identifier="example",
        model_identifier_source="transcript",
    )


def record(root, metadata):
    data = json.dumps(metadata).encode()
    (root / "metadata.json").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "changes,rc,key,value",
    [
        ({}, 0, "transport", "successful_exit"),
        ({"exit_code": 1}, 1, "transport", "unsuccessful_exit"),
        ({"timed_out": True}, 1, "transport", "unsuccessful_exit"),
        ({"timeout_seconds": 180}, 1, "v1_timeout_budget", "differs"),
        ({"exit_code": False}, 2, "transport", "missing_or_invalid"),
        ({"timed_out": None}, 2, "transport", "missing_or_invalid"),
        (
            {"model_identifier_source": "command-fallback"},
            2,
            "model_receipt",
            "missing_observed_identity",
        ),
    ],
)
def test_baseline(tmp_path, capsys, changes, rc, key, value):
    metadata = dict(baseline(), **changes)
    record(tmp_path, metadata)
    assert main(["baseline", str(tmp_path)]) == rc
    output = capsys.readouterr().out
    assert json.loads(output)[key] == value
    assert str(tmp_path) not in output and "test-only" not in output


def test_treatment_verdict_cannot_override_transport(tmp_path, capsys):
    m = dict(
        baseline(),
        condition="skill",
        treatment_freeze_sha256="f" * 64,
        exit_code=1,
        timed_out=True,
        terminal_state="incomplete",
    )
    digest = record(tmp_path, m)
    args = ["treatment", str(tmp_path)]
    assert main(args) == 2
    partial = json.loads(capsys.readouterr().out)
    assert partial["transport"] == "unsuccessful_exit"
    assert partial["technical_verdict"] == "missing_or_invalid"
    v = {k: m[k] for k in ("protocol", "run_id", "exit_code", "timed_out", "terminal_state")}
    v.update(
        kind="agent-qualification-pre-score-run-verdict-v1", valid=True, metadata_sha256=digest
    )
    verdict = tmp_path / "pre-score-verdict.json"
    verdict.write_text(json.dumps(v))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["technical_verdict"] == "accepted"
    for field, value in [("metadata_sha256", "0" * 64), ("exit_code", True), ("valid", 1)]:
        verdict.write_text(json.dumps(dict(v, **{field: value})))
        assert main(args) == 2
        assert json.loads(capsys.readouterr().out)["technical_verdict"] == "missing_or_invalid"


def test_wrong_generation_and_unreadable_inputs(tmp_path, capsys):
    args = ["baseline", str(tmp_path)]
    assert main(args) == 2
    record(tmp_path, dict(baseline(), protocol="agent-qualification-generalization-v2"))
    assert main(args) == 2
    path = tmp_path / "metadata.json"
    path.write_text('{"private":1,"private":2}')
    assert main(args) == 2
    assert "private" not in capsys.readouterr().out


def test_symlinked_receipt_is_rejected_even_when_its_target_is_valid(tmp_path, capsys):
    args = ["baseline", str(tmp_path)]
    record(tmp_path, baseline())
    assert main(args) == 0
    path = tmp_path / "metadata.json"
    path.rename(tmp_path / "other")
    path.symlink_to(tmp_path / "other")
    capsys.readouterr()
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["receipt"] == "missing_invalid_or_unbound"


def write_treatment(root, **changes):
    metadata = dict(
        baseline(),
        agent="codex",
        condition="docs",
        treatment_freeze_sha256="f" * 64,
        terminal_state="completed",
    )
    metadata.update(changes)
    digest = record(root, metadata)
    verdict = {
        k: metadata[k] for k in ("protocol", "run_id", "exit_code", "timed_out", "terminal_state")
    }
    verdict.update(
        kind="agent-qualification-pre-score-run-verdict-v1", valid=True, metadata_sha256=digest
    )
    (root / "pre-score-verdict.json").write_text(json.dumps(verdict))


@pytest.mark.parametrize("freeze", ["", "yes", "f" * 63, "F" * 64, "f" * 64 + "\n", True, ["f"]])
def test_treatment_requires_a_sha256_freeze_binding(tmp_path, capsys, freeze):
    write_treatment(tmp_path, treatment_freeze_sha256=freeze)
    assert main(["treatment", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)["receipt"] == "missing_invalid_or_unbound"


@pytest.mark.parametrize(
    "state,rc,classification",
    [
        ("completed", 0, "completed"),
        ("completed-with-error-events", 1, "not_completed"),
        ("failed", 1, "not_completed"),
        ("incomplete", 1, "not_completed"),
        ("unreadable", 2, "missing_or_invalid"),
        ("Completed", 2, "missing_or_invalid"),
        ("invented", 2, "missing_or_invalid"),
        ("", 2, "missing_or_invalid"),
        (None, 2, "missing_or_invalid"),
    ],
)
def test_terminal_states_follow_the_frozen_runner(tmp_path, capsys, state, rc, classification):
    write_treatment(tmp_path, terminal_state=state)
    assert main(["treatment", str(tmp_path)]) == rc
    assert json.loads(capsys.readouterr().out)["terminal_event"] == classification


@pytest.mark.parametrize("missing", ["dir_fd", "O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"])
def test_unsupported_platform_is_not_an_adverse_result(tmp_path, capsys, monkeypatch, missing):
    record(tmp_path, baseline())
    if missing == "dir_fd":
        monkeypatch.setattr(os, "supports_dir_fd", set())
    else:
        monkeypatch.delattr(os, missing)
    assert main(["baseline", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)["receipt"] == "unsupported_platform"


def test_bound_completed_treatment_reads_without_changing_receipts(tmp_path, capsys):
    metadata = dict(
        baseline(),
        agent="codex",
        condition="docs",
        treatment_freeze_sha256="f" * 64,
        terminal_state="completed",
    )
    digest = record(tmp_path, metadata)
    verdict = {
        k: metadata[k] for k in ("protocol", "run_id", "exit_code", "timed_out", "terminal_state")
    }
    verdict.update(
        kind="agent-qualification-pre-score-run-verdict-v1", valid=True, metadata_sha256=digest
    )
    (tmp_path / "pre-score-verdict.json").write_text(json.dumps(verdict))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert main(["treatment", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["terminal_event"] == "completed"
    assert main(["baseline", str(tmp_path)]) == 2
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
