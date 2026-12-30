"""Optional comparison with the local pinned PythonMatchingEngine checkout."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from tracebook.conformance import ExternalProcessAdapterFactory
from tracebook.scaffold.depth import probe

UPSTREAM = "f94150294a85d7b415ca4518590b5a661d6f9958"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def native():
    source = os.environ.get("PYTHON_MATCHING_ENGINE_PATH")
    if not source:
        pytest.skip("set PYTHON_MATCHING_ENGINE_PATH to the pinned checkout")
    path = Path(source).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True)
    assert revision.strip() == UPSTREAM
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(path), str(ROOT / "src")])

    def candidate(module, *args):
        return ExternalProcessAdapterFactory(
            [sys.executable, "-m", module, *args], cwd=ROOT, env=env, timeout_seconds=10
        )

    return candidate


def test_python_matching_engine_full_reader_preserves_both_dimensions(native):
    report = probe(native("integrations.scaffold_python.engine"))
    assert report["passed"] == 4 and report["first_failure"] is None, report
    assert [row["last_pass"] for row in report["checks"]] == [16] * 4


@pytest.mark.parametrize("requested", [3, 5])
def test_top_price_api_is_limited_to_requested_levels_but_retains_entire_queue(native, requested):
    factory = native("integrations.adapter_depth.top_prices", "--levels", str(requested))
    report = probe(factory, levels=8, orders=12)
    assert report["different"] == 2 and report["errors"] == 0, report
    bids, asks, bid_queue, ask_queue = report["checks"]
    for row in (bids, asks):
        assert row["reason"] == "missing_tail"
        assert row["last_pass"] == requested and row["first_failure"] == requested + 1
        assert row["missing"]["order_id"] == 1000
    for row in (bid_queue, ask_queue):
        assert row["status"] == "pass"
        assert row["observed"] == {"levels": 1, "orders": 12}


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_DEPTH_GO") != "1",
    reason="set TRACEBOOK_TEST_DEPTH_GO=1 with the pinned Intrepid modules cached",
)
def test_three_level_study_control_escapes_both_doctor_suites_but_stops_the_probe(tmp_path):
    from functools import partial

    from integrations.starter_coverage.controls import CLEAN, Control
    from integrations.starter_coverage.native import native_engine
    from tracebook.scaffold.checks import fixtures
    from tracebook.scaffold.doctor import diagnose
    from tracebook.scaffold.project import publish

    project = publish(tmp_path / "inputs", fixtures(extended=True))
    with native_engine() as factory:
        for baseline in (factory, partial(Control, factory=factory, fault=CLEAN)):
            assert probe(baseline)["passed"] == 4
        capped = partial(Control, factory=factory, fault="three-level-cap")
        assert diagnose(project, capped)["passed"] == 11
        assert diagnose(project, capped, extended=True)["passed"] == 21
        measured = probe(capped)
        assert measured["errors"] == 0
        assert [row["first_failure"] for row in measured["checks"]] == [4, 4, None, None]
        assert [row["last_pass"] for row in measured["checks"]] == [3, 3, 16, 16]


def test_saved_first_native_price_failure_replays_in_the_ordinary_comparator(native, tmp_path):
    from tracebook.conformance import run_conformance
    from tracebook.events import load_market_events
    from tracebook.scaffold.depth._cases import plan
    from tracebook.scaffold.depth._trace import save

    factory = native("integrations.adapter_depth.top_prices", "--levels", "3")
    report = probe(factory, levels=8, orders=12)
    output = tmp_path / "bids.jsonl"
    first = report["first_failure"]
    save(output, plan(**report["limits"]), first)
    assert first["name"] == "bids-levels"
    assert first["event_count"] == first["event_index"] == 4
    replay = run_conformance(load_market_events(output), factory)
    assert replay.divergence.to_dict() == report["checks"][0]["divergence"]
    assert replay.to_dict()["trace"]["sha256"] == first["trace_sha256"]
