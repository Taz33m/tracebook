"""Replay exports captured straight from the pinned pro-rata engine."""

import json
import os
from pathlib import Path
import subprocess  # nosec B404

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/snapshots/series"
MAPPING = ROOT / "examples/snapshots/go/checkpoint-map.json"


def test_coarse_checkpoints_hide_one_transient_allocation():
    fine = (EXAMPLES / "fine.jsonl").read_bytes().splitlines()
    coarse = (EXAMPLES / "coarse.jsonl").read_bytes().splitlines()
    assert coarse == fine[1::2]
    assert [json.loads(line)["index"] for line in fine] == [1, 2, 3, 4]
    orders = json.loads(fine[2])["book"]["Orders"]
    assert [(row["client_order_id"], row["remaining_qty"]) for row in orders] == [
        ("11", 666666),
        ("12", 1333334),
    ]
    assert json.loads(fine[3])["book"]["Orders"] is None


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_GO_NATIVE") != "1", reason="requires cached Go dependencies"
)
def test_rebuild_checkpoint_series_with_pinned_engine(tmp_path):
    env = {**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOPROXY": "off"}
    binary = tmp_path / "capture"
    subprocess.run(  # nosec B603 B607
        ["go", "build", "-mod=readonly", "-o", binary, "../snapshot_exports/series/main.go"],
        cwd=ROOT / "integrations/intrepid_orderbook",
        env=env,
        check=True,
        timeout=120,
    )
    for mode in ("fine", "coarse"):
        actual = subprocess.check_output([binary, mode], env=env, timeout=10)  # nosec B603
        assert actual == (EXAMPLES / f"{mode}.jsonl").read_bytes()
