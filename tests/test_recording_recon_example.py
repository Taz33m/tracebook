"""Native UUIDs and padded client IDs survive a complete review, replay and diff."""

import json
from pathlib import Path

from tracebook.conformance.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recording/ids/open"
SOURCE = str(EXAMPLE / "commands.jsonl")
RULES = ["--mapping", str(EXAMPLE.parent / "reviewed.json")]
COLUMNS = ["--actual-map", str(EXAMPLE / "columns.json"), "--anonymous-missing-owner"]
EXPECTED = EXAMPLE / "expected.jsonl"


def test_full_example_reuses_both_checked_pins_without_exposing_native_identifiers(
    tmp_path, capsysbinary
):
    assert (
        main(
            [
                "record",
                "check",
                SOURCE,
                *RULES,
                "--include-source-digest",
                "--expected",
                str(EXPECTED),
            ]
        )
        == 0
    )
    receipt = json.loads(capsysbinary.readouterr().out)
    assert receipt["expected_trace_checked"] and receipt["events"] == 10
    pinned = ["--expect-trace", receipt["trace_sha256"]]
    normalized = tmp_path / "orders.jsonl"
    assert main(["record", "translate", SOURCE, *RULES, *pinned, "--output", str(normalized)]) == 0
    assert normalized.read_bytes() == EXPECTED.read_bytes()
    assert main(["snapshot", str(normalized)]) == 0
    reference = tmp_path / "reference.json"
    reference.write_bytes(capsysbinary.readouterr().out)
    actual = tmp_path / "actual.json"
    assert (
        main(
            [
                "record",
                "reconcile",
                SOURCE,
                str(EXAMPLE / "observed.json"),
                *RULES,
                *COLUMNS,
                *pinned,
                "--expect-source",
                receipt["source_sha256"],
                "--output",
                str(actual),
            ]
        )
        == 0
    )
    assert main(["diff", str(reference), str(actual), "--json"]) == 0
    result = json.loads(capsysbinary.readouterr().out)
    assert result["matches"] and result["levels"] == 4
    assert result["order_coverage"] == dict(
        expected=5, actual=5, shared_at_level=5, shared_priority_queues=1, owners_compared=5
    )
    assert result["checked"] == ["depth", "orders", "priority", "owners"]
    for token in ("Desk-A", "0007", "c019b003", "retired-client", "old-desk"):
        assert token not in json.dumps([result, receipt])
        assert all(token not in path.read_text() for path in tmp_path.iterdir())
