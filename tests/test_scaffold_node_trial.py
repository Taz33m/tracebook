"""Exercise the optional pinned TypeScript trial without downloading dependencies."""

import os
from pathlib import Path
import shutil

import pytest

from tracebook.conformance.external import ExternalProcessAdapterFactory
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.doctor import diagnose
from tracebook.scaffold.node import render
from tracebook.scaffold.project import combine, publish

EXAMPLE = Path(__file__).resolve().parents[1] / "integrations/scaffold_node"


@pytest.fixture
def trial(tmp_path):
    modules = os.environ.get("TRACEBOOK_NODE_TRIAL_MODULES")
    if not modules:
        pytest.skip("set TRACEBOOK_NODE_TRIAL_MODULES to a locked npm ci node_modules directory")
    project = publish(tmp_path / "trial", combine(render(), fixtures()))
    for path in EXAMPLE.glob("*.mjs"):
        shutil.copyfile(path, project / path.name)
    shutil.copytree(modules, project / "node_modules")
    return project, ExternalProcessAdapterFactory(["node", "adapter.mjs"], cwd=project)


def test_pinned_node_book_exposes_priority_loss_in_native_modify(trial):
    project, factory = trial
    report = diagnose(project, factory)
    assert report["engine"]["name"] == "nodejs-order-book"
    assert report["engine"]["version"] == "11.0.0"
    assert report["errors"] == 0, report
    differences = [row for row in report["checks"] if row["status"] != "pass"]
    assert [row["name"] for row in differences] == ["reduce"]
    divergence = differences[0]["divergence"]
    assert divergence["event_index"] == 3
    assert divergence["path"] == "$.state.books[0].bids[0].order_id"
    assert (divergence["reference"], divergence["candidate"]) == (1, 2)


def test_direct_checks_detect_native_priority_and_validate_maker_fills(trial):
    import subprocess

    project, _ = trial
    result = subprocess.run(
        ["node", "--test", "--test-reporter=tap", "checks.test.mjs"],
        cwd=project,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 1
    failures = [line for line in result.stdout.splitlines() if line.startswith("not ok ")]
    assert len(failures) == 1 and "reduce priority" in failures[0], result.stdout
    assert "maker sequence" in result.stdout and "crossing replacement" in result.stdout
