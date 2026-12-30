"""One command scans the recording and publishes an independent observed book."""

import json
from pathlib import Path

from tracebook.conformance.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recording/ids"
RULES = ["--mapping", str(EXAMPLE / "reviewed.json")]
COMMANDS = EXAMPLE / "commands.jsonl"
UUID = "c019b003-4c6d-4dcc-9800-6d3e3fdf1edf"


def test_resolve_complete_native_book_for_diff_with_explicit_both_pins(tmp_path, capsysbinary):
    data = tmp_path / "native.csv"
    data.write_text("market,side,price,quantity,client,desk\nAAA,B,100,3,0007,Desk-B\n")
    columns = tmp_path / "map"
    columns.write_text(
        json.dumps(
            dict(
                fields=dict(order_id="client", owner="desk", symbol="market"),
                side_values=dict(B="bid", S="ask"),
            )
        )
    )
    assert main(["record", "check", str(COMMANDS), *RULES, "--include-source-digest"]) == 0
    check = json.loads(capsysbinary.readouterr().out)
    args = [
        "record",
        "reconcile",
        str(COMMANDS),
        str(data),
        *RULES,
        "--actual-map",
        str(columns),
        "--expect-trace",
        check["trace_sha256"],
        "--expect-source",
        check["source_sha256"],
    ]
    assert main(args) == 0
    observed = capsysbinary.readouterr()
    assert not observed.err
    assert json.loads(observed.out) == {
        "books": [
            {
                "symbol": "AAA",
                "bids": [dict(order_id=2, owner=2, price="100", remaining_quantity="3")],
                "asks": [],
            }
        ]
    }
    output = tmp_path / "resolved.json"
    assert main([*args, "--output", str(output)]) == 0
    assert output.read_bytes() == observed.out and not capsysbinary.readouterr().out
    # The actual final recording has no resting orders. Resolving a known stale
    # order must preserve the difference for the separate book comparison.
    assert main(["snapshot", str(EXAMPLE / "expected.jsonl")]) == 0
    expected = tmp_path / "expected.json"
    expected.write_bytes(capsysbinary.readouterr().out)
    assert main(["diff", str(expected), str(output), "--json"]) == 1
    report = json.loads(capsysbinary.readouterr().out)
    assert report["differences"][0]["queue"]["unexpected"] == ["2"]
