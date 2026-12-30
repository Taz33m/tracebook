import json
from pathlib import Path

from tracebook.conformance.cli import main
from tracebook.snapshots.read import parse_json


def test_get_a_reference_for_the_go_comparison_without_an_adapter(capsys):
    trace = (
        Path(__file__).resolve().parents[1]
        / "integrations"
        / "regression_pairs"
        / "changed-go.jsonl"
    )
    args = [
        "snapshot",
        str(trace),
        "--algorithm",
        "pro_rata",
        "--self-trade-policy",
        "CANCEL_RESTING",
    ]
    assert main(args) == 0
    data = capsys.readouterr().out
    assert parse_json(data).has_ids
    asks = json.loads(data)["books"][0]["asks"]
    assert len(asks) == 1 and asks[0]["remaining_quantity"] == "6"
    assert main([*args, "--at", "5"]) == 0
    assert len(json.loads(capsys.readouterr().out)["books"][0]["asks"]) == 3
    assert main([*args, "--at", "0"]) == 0
    assert json.loads(capsys.readouterr().out) == {"books": []}
    assert main([*args, "--at", "7"]) == 2
    assert not capsys.readouterr().out


def test_single_checkpoint_materializes_the_book_once(monkeypatch, capsys):
    from tracebook.conformance.reference import ReferenceEngineAdapter

    calls = []
    original = ReferenceEngineAdapter.snapshot

    def counted(self):
        calls.append(1)
        return original(self)

    trace = Path(__file__).parents[1] / "integrations" / "regression_pairs" / "changed-go.jsonl"
    monkeypatch.setattr(ReferenceEngineAdapter, "snapshot", counted)
    assert main(["snapshot", str(trace)]) == 0
    assert json.loads(capsys.readouterr().out)["books"]
    assert calls == [1]
