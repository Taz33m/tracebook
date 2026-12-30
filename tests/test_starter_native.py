"""Pinned native checks run in the existing per-engine integration workflows."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from tracebook.conformance.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_PYTHON_NATIVE") != "1",
    reason="enable after checking out PythonMatchingEngine at its integration pin",
)
def test_python_binding_discloses_unrounded_price(tmp_path, monkeypatch, capsys):
    source = Path(os.environ["PYTHON_MATCHING_ENGINE_PATH"]).resolve(strict=True)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(source), str(ROOT / "src"))))
    output = tmp_path / "native adapter"
    assert main(["scaffold", "python", str(output)]) == 0
    capsys.readouterr()
    shutil.copyfile(ROOT / "integrations/scaffold_python/engine.py", output / "engine.py")
    candidate = ["--timeout", "20", "--candidate", sys.executable, str(output / "engine.py")]
    assert main(["doctor", str(output), "--json", *candidate]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] == 10 and report["errors"] == 0
    (mismatch,) = (row for row in report["checks"] if row["status"] != "pass")
    assert mismatch["name"] == "tick-grid"
    diff = mismatch["divergence"]
    assert (diff["event_index"], diff["path"]) == (1, "$.state.books[0].bids[0].price")
    assert (diff["reference"], diff["candidate"]) == ("100", "100.004")
    assert main(["doctor", str(output), "--extended", "--json", *candidate]) == 1
    extra = json.loads(capsys.readouterr().out)
    assert extra["passed"] == 20 and extra["errors"] == 0
    assert [check for check in extra["checks"] if check["status"] != "pass"] == [mismatch]
    trace = ROOT / "integrations/python_matching_engine/fifo-compatible.jsonl"
    result = tmp_path / "fifo.json"
    assert main(["run", str(trace), "--output", str(result), *candidate]) == 0
    receipt = json.loads(result.read_text())
    assert receipt["compared_events"] == 13
    assert receipt["final_state_hash"] == (
        "21a9606e7c77c3b239259f5032245c6330ddcd1d3f7fa25394612d9818becee3"
    )
