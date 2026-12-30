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


def test_identical_depth_with_shifted_ids_owners_or_priority_still_fails_diff(
    tmp_path, capsysbinary
):
    assert main(["snapshot", str(EXPECTED)]) == 0
    reference = tmp_path / "reference.json"
    reference.write_bytes(capsysbinary.readouterr().out)
    native = tmp_path / "observed.json"

    def changed(mutator):
        data = json.loads((EXAMPLE / "observed.json").read_bytes())
        bids = data["book"]["books"][-1]["bids"]
        mutator(bids)
        native.write_text(json.dumps(data))
        assert main(["record", "reconcile", SOURCE, str(native), *RULES, *COLUMNS]) == 0
        projected = tmp_path / "resolved.json"
        projected.write_bytes(capsysbinary.readouterr().out)
        assert main(["diff", str(reference), str(projected), "--json"]) == 1
        result = json.loads(capsysbinary.readouterr().out)
        [level] = result["differences"]
        assert not result["matches"] and level["expected"] == level["actual"]
        return level["queue"]

    shift = changed(lambda rows: rows[1].update(client_ref="retired-client"))
    assert shift["missing"] == ["3"] and shift["unexpected"] == ["1"]
    owner = changed(lambda rows: rows[2].update(desk="Desk-B"))
    assert owner["reassigned"] == [dict(order_id="4", expected="4", actual="2")]
    named = changed(lambda rows: rows[0].update(desk="-1"))
    assert named["reassigned"] == [dict(order_id="2", expected="-1", actual="4")]
    priority = changed(lambda rows: rows.reverse())
    assert priority["first_shared_priority_change"] == dict(position=1, expected="3", actual="4")


def test_additional_known_order_survives_projection_as_an_unexpected_order(tmp_path, capsysbinary):
    data = json.loads((EXAMPLE / "observed.json").read_bytes())
    data["book"]["books"][-1]["asks"].append(
        dict(client_ref="taker", desk="Desk-B", ticks=10200, leaves=30)
    )
    native = tmp_path / "more.json"
    native.write_text(json.dumps(data))
    assert main(["record", "reconcile", SOURCE, str(native), *RULES, *COLUMNS]) == 0
    actual = tmp_path / "actual.json"
    actual.write_bytes(capsysbinary.readouterr().out)
    assert main(["snapshot", str(EXPECTED)]) == 0
    expected = tmp_path / "expected.json"
    expected.write_bytes(capsysbinary.readouterr().out)
    assert main(["diff", str(expected), str(actual), "--json"]) == 1
    report = json.loads(capsysbinary.readouterr().out)
    assert report["order_coverage"]["actual"] == 6
    assert report["differences"][0]["queue"]["unexpected"] == ["5"]
