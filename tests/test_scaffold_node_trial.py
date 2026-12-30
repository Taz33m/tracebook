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
    project = publish(tmp_path / "trial", combine(render(), fixtures(extended=True)))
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


def test_node_priority_loss_survives_an_intervening_fill(trial):
    project, factory = trial
    report = diagnose(project, factory, extended=True)
    assert (report["passed"], report["errors"]) == (19, 0)
    differences = {
        entry["name"]: entry["divergence"]
        for entry in report["checks"]
        if entry["status"] == "different"
    }
    assert set(differences) == {"reduce", "partial-reduce"}
    loss = differences["partial-reduce"]
    assert (loss["event_index"], loss["reference"], loss["candidate"]) == (4, 1, 2)
    assert loss["path"] == "$.state.books[0].bids[0].order_id"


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


def test_trial_identity_describes_exact_installed_dependencies(trial):
    import hashlib

    from tracebook.conformance.model import ConformanceConfig

    project, factory = trial
    root = project / "node_modules"
    digest = hashlib.sha256()

    def visit(folder):
        for entry in sorted(folder.iterdir()):
            if entry == root / ".package-lock.json":
                continue
            if entry.is_dir():
                visit(entry)
            else:
                name = entry.relative_to(root).as_posix()
                checksum = hashlib.sha256(entry.read_bytes()).hexdigest()
                digest.update(f"{name}\0{checksum}\n".encode())

    visit(root)
    adapter = factory(ConformanceConfig())
    try:
        assert adapter.metadata.revision == "npm:nodejs-order-book@11.0.0"
        assert adapter.metadata.snapshot_id == "sha256:" + digest.hexdigest()
    finally:
        adapter.close()


@pytest.mark.parametrize("entry", ["nodejs-order-book/dist/cjs/index.js", "denque/index.js"])
def test_trial_refuses_an_edited_engine_or_dependency_before_loading_it(trial, entry):
    from tracebook.conformance.external import AdapterProtocolError
    from tracebook.conformance.model import ConformanceConfig

    project, factory = trial
    (project / "node_modules" / entry).write_text("throw new Error('stale module ran');\n")
    with pytest.raises(AdapterProtocolError, match="dependency snapshot differs"):
        factory(ConformanceConfig())


def test_regenerate_and_replay_native_journal_through_real_hooks(trial):
    import json
    import subprocess

    from tracebook.conformance.compare import run_conformance
    from tracebook.recording import translate_recording

    project, factory = trial
    result = subprocess.run(
        ["node", "capture.mjs"], cwd=project, capture_output=True, check=True, timeout=10
    )
    folder = EXAMPLE / "recording"
    assert result.stdout == (folder / "commands.jsonl").read_bytes()
    mapping = json.loads((folder / "reviewed.json").read_bytes())
    events = tuple(translate_recording(folder / "commands.jsonl", mapping))
    assert events[0].order_id == 9007199254740993
    assert events[0].owner == 9007199254740999
    report = run_conformance(events, factory)
    assert report.conformant and report.compared_events == 5, report.divergence


@pytest.mark.parametrize(
    ("case", "before", "after", "index", "path", "expected", "observed"),
    [
        (
            "fifo",
            "buyId: BigInt(buy)",
            "buyId: BigInt(sell)",
            3,
            "$.observation.trades[0].buy_order_id",
            1,
            4,
        ),
        (
            "limit",
            "owner: BigInt(order.accountId)",
            "owner: -1n",
            1,
            "$.state.books[0].bids[0].owner",
            1,
            -1,
        ),
        (
            "reject",
            "return this.native.cancel(String(id)) ?",
            "return (this.native.cancel(String(id)), true) ?",
            3,
            "$.observation.outcome.reason",
            "ORDER_NOT_ACTIVE",
            None,
        ),
    ],
)
def test_wrong_but_complete_hooks_are_localized(
    trial, case, before, after, index, path, expected, observed
):
    project, factory = trial
    engine = project / "engine.mjs"
    text = engine.read_text()
    assert text.count(before) == 1
    engine.write_text(text.replace(before, after))
    report = diagnose(project, factory, only=(case,))
    assert report["different"] == 1 and report["errors"] == 0, report
    diff = report["checks"][0]["divergence"]
    assert (diff["event_index"], diff["path"]) == (index, path), diff
    assert (diff["reference"], diff["candidate"]) == (expected, observed)


@pytest.mark.parametrize(
    ("profile", "trace", "index", "expected", "observed"),
    [
        ("fifo-limit-v1", 1, 171, 9000000001, 9000000002),
        ("fifo-partial-fill-v1", 2, 43, 9, 11),
    ],
)
def test_seeded_qualifications_reduce_to_the_same_queue_operation(
    trial, profile, trace, index, expected, observed
):
    from tracebook.conformance.model import PinnedCandidateIdentity
    from tracebook.conformance.qualification import run_qualification

    project, _ = trial
    identity = PinnedCandidateIdentity(
        "nodejs-order-book",
        "npm:nodejs-order-book@11.0.0",
        "sha256:7f5080880c01272855ef5c75526e5984b998cc0ebe1a5078f66ce85aefc60700",
    )
    factory = ExternalProcessAdapterFactory(
        ["node", "adapter.mjs"], cwd=project, expected_identity=identity
    )
    result = run_qualification(
        factory,
        profile,
        suite_version="v2",
        seed=42,
        traces=25,
        events_per_trace=200,
        max_minimize_runs=20,
    )
    assert not result.qualified and result.fixed_cases_passed == 2
    failure = result.campaign.failure
    assert failure.trace.index == trace
    assert failure.original_report.divergence.event_index == index
    reduced = failure.minimization
    assert reduced.one_minimal and not reduced.budget_exhausted
    assert [event.op for event in reduced.events] == ["new", "new", "reduce"]
    diff = reduced.report.divergence
    assert (diff.event_index, diff.path) == (3, "$.state.books[0].asks[0].order_id")
    assert (diff.reference, diff.candidate) == (expected, observed)


@pytest.mark.parametrize(
    ("quantity", "reason"),
    [(0.0000001, "does not fit 6 decimal places"), (10**12, "exceeds safe integer range")],
)
def test_native_number_limits_fail_as_adapter_errors_instead_of_order_rejections(
    trial, quantity, reason
):
    from tracebook.conformance.external import AdapterProtocolError
    from tracebook.conformance.model import ConformanceConfig
    from tracebook.events import MarketEvent

    _, factory = trial
    adapter = factory(ConformanceConfig())
    event = MarketEvent.from_mapping(
        dict(op="new", symbol="DEMO", order_id=1, side="BUY", price=100, quantity=quantity)
    )
    try:
        with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*" + reason):
            adapter.apply(event, 1)
    finally:
        adapter.close()
