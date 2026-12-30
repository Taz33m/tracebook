"""Pinned raw upstream exports, read without editing the source rows."""

import io
import json
import os
from pathlib import Path
import subprocess  # nosec B404
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
GO = ROOT / "examples/snapshots/go"


def test_fixture_has_distinct_native_and_client_ids_and_a_real_partial_fill():
    orders = json.loads((GO / "orders.json").read_text())
    assert orders == json.loads((GO / "checkpoint.json").read_text())["Orders"]
    assert orders[0]["id"] == 1 and orders[0]["client_order_id"] == "81"
    assert orders[0]["quantity"] == 3000000 and orders[0]["remaining_qty"] == 1750000
    assert json.loads((GO / "depth.json").read_text())["bids"][0]["quantity"] == 4500000
    assert json.loads((GO / "empty.json").read_text())["Orders"] is None


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_GO_NATIVE") != "1", reason="requires cached Go dependencies"
)
def test_pinned_go_reproduces_raw_dumps(tmp_path):
    env = {**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOPROXY": "off"}
    binary = tmp_path / "capture"
    subprocess.run(  # nosec B603 B607
        ["go", "build", "-mod=readonly", "-o", binary, "../snapshot_exports/capture.go"],
        cwd=ROOT / "integrations/intrepid_orderbook",
        check=True,
        env=env,
        timeout=120,
    )
    for mode in ("empty", "orders", "checkpoint", "depth", "top", "l3"):
        data = subprocess.check_output([binary, mode], env=env, timeout=10)  # nosec B603
        assert data == (GO / f"{mode}.json").read_bytes()


def test_do_not_compare_native_submitted_size_after_partial_fills(tmp_path, capsys):
    from tracebook.conformance.cli import main

    order_file = GO / "orders.json"
    # The submitted size is identical before and after this fill.
    prior = json.loads(order_file.read_text())
    prior[0]["remaining_qty"] = prior[0]["quantity"]
    before = tmp_path / "before.json"
    before.write_text(json.dumps(prior))
    args = ["diff", str(before), str(order_file)]
    assert main(args) == 2
    assert "map quantity explicitly" in capsys.readouterr().err
    fields = tmp_path / "map.json"
    fields.write_text('{"quantity":"remaining_qty"}')
    assert main([*args, "--expected-map", str(fields), "--actual-map", str(fields)]) == 1
    changed = capsys.readouterr().out
    assert "5750000" in changed and "4500000" in changed


def test_raw_orders_and_aggregate_depth_agree_in_converted_units(tmp_path, capsys):
    from tracebook.conformance.cli import main

    assert main(["snapshot", str(GO / "events.jsonl")]) == 0
    reference = tmp_path / "expected.json"
    reference.write_text(capsys.readouterr().out)
    args = ["diff", str(reference), str(GO / "orders.json"), "--actual-map"]
    assert main([*args, str(GO / "order-map.json"), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["checked"] == ["depth", "orders", "priority", "owners"]
    assert result["levels"] == 3
    depth = ["diff", str(reference), str(GO / "depth.json"), "--depth-only", "--json"]
    assert main(depth) == 1
    capsys.readouterr()
    assert main([*depth, "--actual-map", str(GO / "depth-map.json")]) == 0
    assert json.loads(capsys.readouterr().out)["checked"] == ["depth"]


def test_native_l3_uses_engine_ids_and_observes_owners(capsys):
    from tracebook.conformance.cli import main

    args = [
        "diff",
        str(GO / "orders.json"),
        str(GO / "l3.json"),
        "--expected-map",
        str(GO / "order-map.json"),
        "--actual-map",
        str(GO / "l3-map.json"),
        "--json",
    ]
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["checked"] == ["depth", "orders"]
    assert "owners" in report["unchecked"] and "priority" in report["unchecked"]
    assert report["order_coverage"]["owners_compared"] == 0
    assert report["order_coverage"]["shared_priority_queues"] == 0
    queue = report["differences"][0]["queue"]
    assert queue["missing"] == ["81", "92"]
    assert queue["unexpected"] == ["1", "2"]
    assert main(args[:-1]) == 1
    assert "client IDs or engine IDs" in capsys.readouterr().out
    assert main([*args, "--depth-only"]) == 0
    assert json.loads(capsys.readouterr().out)["checked"] == ["depth"]


def test_native_checkpoint_and_raw_order_export_preserve_the_same_queue(capsys):
    from tracebook.conformance.cli import main

    args = [
        "diff",
        str(GO / "orders.json"),
        str(GO / "checkpoint.json"),
        "--expected-map",
        str(GO / "order-map.json"),
        "--actual-map",
        str(GO / "checkpoint-map.json"),
    ]
    assert main(args) == 0
    assert "Checked  depth, orders, priority, owners" in capsys.readouterr().out


def test_empty_native_checkpoint_is_only_empty_by_explicit_contract():
    from tracebook.snapshots.read import parse_json

    config = json.loads((GO / "checkpoint-map.json").read_text())
    raw = (GO / "empty.json").read_text()
    assert parse_json(raw, config) == parse_json('{"symbol":"TEST","bids":[],"asks":[]}')
    assert parse_json(raw, config).symbols == {"TEST"}
    with pytest.raises(ValueError, match="array"):
        parse_json(raw, {**config, "null_rows_empty": False})
    with pytest.raises(ValueError, match="missing"):
        parse_json('{"Symbol":"TEST"}', config)
    with pytest.raises(ValueError, match="array"):
        parse_json('{"Symbol":"TEST","Orders":false}', config)
    invalid: object
    for invalid in (1, None, "true", []):
        with pytest.raises(ValueError, match="boolean"):
            parse_json(raw, {**config, "null_rows_empty": invalid})
    with pytest.raises(ValueError, match="symbol_field"):
        parse_json('{"Orders":null}', {"rows": "Orders", "null_rows_empty": True})


def test_native_snapshot_depth_is_a_comparison_boundary_not_an_output_limit(capsys):
    from tracebook.conformance.cli import main

    args = ["diff", str(GO / "depth.json"), str(GO / "top.json")]
    assert main([*args, "--limit", "1"]) == 1
    assert "TEST BID @ 10000" in capsys.readouterr().out
    assert main([*args, "--levels-per-side", "1"]) == 0
    output = capsys.readouterr().out
    assert "Match across 2 price levels" in output
    assert "Best 1 per side and symbol" in output
    assert "Omitted levels  expected 1, actual 0" in output
    assert "deeper_levels" in output
    assert main([*args, "--json", "--levels-per-side", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["scope"]["expected_omitted_levels"] == 1
    assert main([*args, "--levels-per-side", "0"]) == 2
    assert "positive integer" in capsys.readouterr().err


def test_documented_checkpoint_comparison_preserves_the_unknown_event_boundary(capsys, monkeypatch):
    from tracebook.conformance.cli import short_main

    assert short_main(["snapshot", str(GO / "events.jsonl"), "--emit", "frame"]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO(capsys.readouterr().out))
    args = [
        "diff",
        "-",
        str(GO / "checkpoint.json"),
        "--actual-map",
        str(GO / "checkpoint-map.json"),
    ]
    assert short_main(args) == 0
    output = capsys.readouterr().out
    assert output.startswith("Match across 3 price levels\n")
    assert "Event checkpoint  expected 5, actual unknown" in output
    guide = (ROOT / "docs/snapshots.md").read_text()
    assert output in guide
    assert (GO / "order-map.json").read_text() in guide
