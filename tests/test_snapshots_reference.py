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


def test_export_ordered_executions_and_outcomes_at_same_cutoff(capsys):
    trace = (
        Path(__file__).parents[1]
        / "integrations/orderbook_rs/regressions/flash-issue-88-reduced.jsonl"
    )
    args = ["snapshot", str(trace), "--tick-size", "1", "--quantity-decimal-places", "0", "--emit"]
    assert main([*args, "fills"]) == 0
    fills = json.loads(capsys.readouterr().out)
    assert [f["buy_order_id"] for f in fills] == [146075, 146075, 185199]
    assert main([*args, "fills", "--at", "3"]) == 0
    assert json.loads(capsys.readouterr().out) == fills[:1]
    assert main([*args, "outcomes", "--at", "3"]) == 0
    assert json.loads(capsys.readouterr().out) == [dict(status="applied", reason=None)] * 3


def test_quickstart_replays_the_go_difference_from_documented_files(capsys):
    root = Path(__file__).parents[1]
    example = root / "examples/snapshots"
    events = root / "integrations/regression_pairs/changed-go.jsonl"
    args = [
        "snapshot",
        str(events),
        "--algorithm",
        "pro_rata",
        "--self-trade-policy",
        "CANCEL_RESTING",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(
        (example / "expected.json").read_text()
    )
    assert (
        main(
            [
                "diff",
                str(example / "expected.json"),
                str(example / "native.csv"),
                "--actual-map",
                str(example / "columns.json"),
            ]
        )
        == 1
    )
    out = capsys.readouterr().out
    assert "Different across 1 price level\n" in out
    assert "X ASK @ 100" in out and "unexpected order 3" in out
    for path in ["README.md", "docs/snapshots.md"]:
        assert f"```text\n{out}```" in (root / path).read_text(encoding="utf-8")
