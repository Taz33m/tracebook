import hashlib
import json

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
    path.rename(tmp_path / "other")
    path.symlink_to(tmp_path / "other")
    assert main(args) == 2
    assert "private" not in capsys.readouterr().out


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
