"""Pinned raw upstream exports, read without editing the source rows."""

import json
import os
from pathlib import Path
import subprocess  # nosec B404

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
