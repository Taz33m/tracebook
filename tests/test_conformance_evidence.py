from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from tracebook.conformance.qualification import run_qualification
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.conformance.cli import main
from tracebook.conformance.evidence import (
    MANIFEST_FILENAME,
    candidate_snapshot_id,
    load_evidence_plan,
    prepare_evidence_workspace,
    verify_evidence_plan,
    write_evidence_manifest,
)
from tracebook.conformance.external import AdapterProtocolError, ExternalProcessAdapter
from tracebook.conformance.junit import render_junit
from tracebook.conformance.model import (
    ConformanceConfig,
    ConformanceError,
    EngineMetadata,
    PinnedCandidateIdentity,
)


def _artifact_id(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _candidate(tmp_path: Path) -> Path:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "README.md").write_text("candidate\n", encoding="utf-8")
    (candidate / "src").mkdir()
    (candidate / "src" / "engine.txt").write_text("price-time\n", encoding="utf-8")
    (candidate / ".git").mkdir()
    (candidate / ".git" / "HEAD").write_text("ignored\n", encoding="utf-8")
    return candidate


def _plan(tmp_path: Path) -> tuple[Path, dict]:
    candidate = _candidate(tmp_path)
    plan_path = prepare_evidence_workspace(
        candidate,
        tmp_path / "evidence",
        candidate_name="example/matcher",
        candidate_revision="abc123",
    )
    return plan_path, json.loads(plan_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _reference_bundle():
    return run_qualification(ReferenceEngineAdapter, seed=42).to_dict()


def _qualification(plan: dict) -> dict:
    payload = deepcopy(_reference_bundle())
    metadata = {**plan["candidate"], "version": "1.2.3", "language": "Rust"}
    suite = payload["suite"]["report"]
    for record in [
        payload,
        suite,
        payload["campaign"],
        *(case["report"] for case in suite["cases"]),
    ]:
        record["candidate_engine"] = metadata
    _refresh_id(payload)
    return payload


def _refresh_id(payload):
    suite = payload["suite"]
    payload["qualification_id"] = _artifact_id(
        {
            "qualification_version": payload["qualification_version"],
            "profile": payload["profile"],
            "suite_id": suite["suite_id"],
            "suite_hash": suite["suite_hash"],
            "selected_cases": suite["selected_cases"],
            "suite_report": suite["report"],
            "campaign": payload["campaign"],
        }
    )


def _write_bundle(root: Path, payload: dict) -> None:
    root.mkdir()
    (root / "qualification.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (root / "campaign.json").write_text(
        json.dumps(payload["campaign"], indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (root / "suite.json").write_text(
        json.dumps(payload["suite"]["report"], indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (root / "qualification.xml").write_text(render_junit(payload), encoding="utf-8")


def _write_pair(plan_path: Path, plan: dict, payload: dict) -> None:
    for run in plan["runs"]:
        _write_bundle(plan_path.parent / run["qualification_dir"], payload)


def test_prepare_creates_two_clean_roots_and_pins_snapshot(tmp_path):
    candidate = _candidate(tmp_path)
    snapshot = candidate_snapshot_id(candidate)

    plan_path = prepare_evidence_workspace(
        candidate,
        tmp_path / "evidence",
        candidate_name="example/matcher",
        candidate_revision="abc123",
        expected_snapshot=snapshot,
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    assert plan["candidate"] == {
        "name": "example/matcher",
        "revision": "abc123",
        "snapshot_id": snapshot,
    }
    assert plan["qualification"]["profile"] == "fifo-limit-v1"
    assert plan["qualification"]["seed"] == 42
    assert plan["qualification"]["traces"] == 25
    assert plan["qualification"]["events_per_trace"] == 200
    assert [run["run_id"] for run in plan["runs"]] == ["run-1", "run-2"]
    for run in plan["runs"]:
        root = plan_path.parent / "runs" / run["run_id"]
        assert candidate_snapshot_id(root / "candidate") == snapshot
        assert not (root / "candidate" / ".git").exists()
        assert (root / "adapter").is_dir()
        assert (root / "build").is_dir()
        assert (root / "cache").is_dir()
        assert not (root / "qualification").exists()


def test_prepare_refuses_snapshot_mismatch_and_nested_workspace(tmp_path):
    candidate = _candidate(tmp_path)

    with pytest.raises(ConformanceError, match="does not match"):
        prepare_evidence_workspace(
            candidate,
            tmp_path / "wrong",
            candidate_name="example/matcher",
            candidate_revision="abc123",
            expected_snapshot="sha256:wrong",
        )
    with pytest.raises(ConformanceError, match="outside candidate source"):
        prepare_evidence_workspace(
            candidate,
            candidate / "evidence",
            candidate_name="example/matcher",
            candidate_revision="abc123",
        )


def test_prepare_refuses_a_symlinked_candidate_root(tmp_path):
    candidate = _candidate(tmp_path)
    alias = tmp_path / "candidate-link"
    alias.symlink_to(candidate, target_is_directory=True)

    with pytest.raises(ConformanceError, match="real directory"):
        candidate_snapshot_id(alias)
    with pytest.raises(ConformanceError, match="real directory"):
        prepare_evidence_workspace(
            alias,
            tmp_path / "evidence",
            candidate_name="example/matcher",
            candidate_revision="abc123",
        )


def test_verify_writes_grading_manifest_for_identical_canonical_pair(tmp_path):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    _write_pair(plan_path, plan, payload)

    manifest_path = write_evidence_manifest(plan_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest_path.name == MANIFEST_FILENAME
    assert manifest["status"] == "qualified"
    assert manifest["candidate"] == plan["candidate"]
    assert manifest["equality"] == {
        "terminal_result": True,
        "candidate_metadata": True,
        "campaign_id": True,
        "qualification_id": True,
        "counts_and_coverage": True,
        "artifact_bytes": True,
    }
    assert len(manifest["runs"]) == 2
    assert manifest["runs"][0]["files"] == manifest["runs"][1]["files"]


def test_verify_refuses_unpinned_metadata_and_changed_candidate(tmp_path):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    payload["candidate_engine"]["revision"] = "wrong"
    _write_pair(plan_path, plan, payload)

    with pytest.raises(ConformanceError, match="candidate revision"):
        verify_evidence_plan(plan_path)

    for run in plan["runs"]:
        qualification = plan_path.parent / run["qualification_dir"]
        for child in qualification.iterdir():
            child.unlink()
        qualification.rmdir()
    payload = _qualification(plan)
    _write_pair(plan_path, plan, payload)
    candidate_file = plan_path.parent / plan["runs"][0]["candidate_root"] / "README.md"
    candidate_file.write_text("mutated\n", encoding="utf-8")

    with pytest.raises(ConformanceError, match="candidate tree changed"):
        verify_evidence_plan(plan_path)


def test_verify_refuses_noncanonical_or_different_bundle_bytes(tmp_path):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    _write_pair(plan_path, plan, payload)
    first = plan_path.parent / plan["runs"][0]["qualification_dir"] / "campaign.json"
    first.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ConformanceError, match="not the canonical artifact"):
        verify_evidence_plan(plan_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("campaign-result", "terminal result"),
        ("capability-list", "semantic coverage"),
        ("case-inventory", "case inventory"),
        ("candidate-runs", "candidate-run count"),
    ),
)
def test_verify_refuses_incomplete_or_substituted_claims(tmp_path, mutation, message):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    if mutation == "campaign-result":
        payload["campaign"]["conformant"] = False
    elif mutation == "capability-list":
        payload["campaign"]["semantic_coverage"]["covered_capabilities"] = []
    elif mutation == "case-inventory":
        payload["suite"]["report"]["cases"][0]["name"] = "substituted"
    else:
        payload["candidate_runs"] -= 1
    _write_pair(plan_path, plan, payload)

    with pytest.raises(ConformanceError, match=message):
        verify_evidence_plan(plan_path)


def test_manifest_output_stays_at_workspace_root_and_plan_must_be_real(tmp_path):
    plan_path, plan = _plan(tmp_path)
    _write_pair(plan_path, plan, _qualification(plan))

    with pytest.raises(ConformanceError, match="workspace root"):
        write_evidence_manifest(plan_path, "nested/manifest.json")

    custom = write_evidence_manifest(plan_path, "review.json")
    assert custom == plan_path.parent / "review.json"

    plan_link = tmp_path / "plan-link.json"
    plan_link.symlink_to(plan_path)
    with pytest.raises(ConformanceError, match="real evidence-plan.json"):
        verify_evidence_plan(plan_link)


def test_verify_requires_all_prepared_roots_to_remain_real_directories(tmp_path):
    plan_path, plan = _plan(tmp_path)
    _write_pair(plan_path, plan, _qualification(plan))
    cache = plan_path.parent / plan["runs"][0]["cache_root"]
    cache.rmdir()

    with pytest.raises(ConformanceError, match="cache_root is not a real directory"):
        verify_evidence_plan(plan_path)


def test_engine_metadata_can_bind_and_validate_task_identity():
    identity = PinnedCandidateIdentity("example/matcher", "abc123", "sha256:tree")
    metadata = EngineMetadata(
        "example/matcher",
        "1.2.3",
        "Rust",
        revision="abc123",
        snapshot_id="sha256:tree",
    )

    identity.validate(metadata)
    assert EngineMetadata.from_dict(metadata.to_dict()) == metadata
    with pytest.raises(ConformanceError, match="candidate revision"):
        identity.validate(
            EngineMetadata(
                "example/matcher",
                "1.2.3",
                "Rust",
                revision="wrong",
                snapshot_id="sha256:tree",
            )
        )


def test_external_adapter_rejects_unpinned_ready_metadata_before_events():
    script = """
import json
import sys

json.loads(sys.stdin.readline())
print(json.dumps({
    "type": "ready",
    "protocol": "tracebook.conformance",
    "protocol_version": 1,
    "engine": {"name": "example/matcher", "version": "1", "language": "Python"},
}), flush=True)
"""
    identity = PinnedCandidateIdentity("example/matcher", "abc123", "sha256:tree")

    with pytest.raises(AdapterProtocolError, match="candidate revision"):
        ExternalProcessAdapter(
            [sys.executable, "-c", script],
            ConformanceConfig(),
            timeout_seconds=1,
            expected_identity=identity,
        )


def test_cli_requires_all_identity_flags_and_drives_evidence_commands(tmp_path, capsys):
    candidate = _candidate(tmp_path)
    workspace = tmp_path / "evidence"
    assert (
        main(
            [
                "evidence-init",
                str(candidate),
                "--workspace",
                str(workspace),
                "--candidate-name",
                "example/matcher",
                "--candidate-revision",
                "abc123",
            ]
        )
        == 0
    )
    assert "Candidate snapshot: sha256:" in capsys.readouterr().out

    plan_path = workspace / "evidence-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _write_pair(plan_path, plan, _qualification(plan))
    assert main(["evidence-verify", str(plan_path)]) == 0
    assert "Evidence pair: PASS" in capsys.readouterr().out

    events = tmp_path / "empty.jsonl"
    events.write_text("", encoding="utf-8")
    assert (
        main(
            [
                "run",
                str(events),
                "--candidate-name",
                "example/matcher",
                "--candidate-cmd",
                f"{sys.executable} -c 'raise SystemExit(99)'",
            ]
        )
        == 2
    )
    assert "must be provided together" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("suite.report.cases.0.events_sha256", "sha256:" + "0" * 64),
        ("suite.report.cases.0.report.trace.name", "different-case"),
        ("suite.report.cases.0.report.trace.sha256", "sha256:" + "0" * 64),
        ("suite.report.cases.0.report.trace.event_count", 0),
        ("suite.report.cases.0.report.compared_events", 0),
        ("suite.report.cases.0.report.config.matching_algorithm", "pro_rata"),
        ("suite.report.cases.0.report.final_state_hash", None),
        ("suite.report.cases.0.report.protocol_version", True),
        ("suite.report.cases.0.report.reference_engine.name", "different-reference"),
        ("suite.report.cases.1.report.reference_engine.version", "different-version"),
        ("campaign.traces.2.seed", 0),
        ("campaign.traces.2.trace_sha256", "sha256:" + "0" * 64),
        ("campaign.semantic_coverage.evidence.partial-fills", 0),
        ("campaign.semantic_coverage.operations", {}),
        ("campaign.semantic_coverage.outcomes", {}),
        ("campaign.semantic_coverage.queue_priority_probes", 0),
        ("campaign.semantic_coverage.trades", 0),
        ("campaign.semantic_coverage.symbols", []),
    ],
)
def test_verify_replays_workload_claims(tmp_path, path, value):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    keys = path.split(".")
    node = payload
    for key in keys[:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    assert type(node[keys[-1]]) is not type(value) or node[keys[-1]] != value
    node[keys[-1]] = value
    _refresh_id(payload)
    _write_pair(plan_path, plan, payload)
    with pytest.raises(ConformanceError, match="reference workload"):
        verify_evidence_plan(plan_path)


def test_verify_rejects_a_different_fixed_suite(tmp_path):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    suite = payload["suite"]
    suite["suite_hash"] = suite["report"]["suite_hash"] = "sha256:" + "a" * 64
    _refresh_id(payload)
    _write_pair(plan_path, plan, payload)
    with pytest.raises(ConformanceError, match="suite_hash"):
        verify_evidence_plan(plan_path)


def test_verifies_non_ascii_candidate_metadata(tmp_path):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    payload["candidate_engine"]["language"] = "日本語"
    _refresh_id(payload)
    _write_pair(plan_path, plan, payload)
    assert verify_evidence_plan(plan_path)["status"] == "qualified"


def test_replaced_valid_plan_cannot_complete_original_qualification(tmp_path):
    path, plan = _plan(tmp_path)
    old_id = plan.pop("plan_id")
    plan["candidate"]["name"] = "other/matcher"
    plan["plan_id"] = _artifact_id(plan)
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ConformanceError, match="plan changed during qualification"):
        write_evidence_manifest(path, expected_plan_id=old_id)
    assert not (path.parent / MANIFEST_FILENAME).exists()


def test_snapshot_streams_large_files_without_changing_the_published_encoding(
    tmp_path, monkeypatch
):
    source = _candidate(tmp_path)
    (source / "large.bin").write_bytes(b"abc" * (2**20) + b"eof")
    launch = source / "launch"
    launch.write_bytes(b"#!/usr/bin/env sh\n")
    launch.chmod(0o755)
    (source / "src" / "link").symlink_to("../large.bin")

    def no_whole_file_read(path):
        pytest.fail(f"snapshot loaded the whole file at once: {path}")

    monkeypatch.setattr(Path, "read_bytes", no_whole_file_read)
    assert candidate_snapshot_id(source) == (
        "sha256:b8119378e878de734022490eff008c9410b540837106151b1b9eac3fb97271a0"
    )


def test_snapshot_does_not_silently_drop_unreadable_directories(tmp_path, monkeypatch):
    source = _candidate(tmp_path)
    scandir = os.scandir

    def unreadable(path):
        if path == str(source / "src"):
            raise PermissionError("unable to enumerate src")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", unreadable)
    with pytest.raises(ConformanceError, match="unable to enumerate src"):
        candidate_snapshot_id(source)


def test_snapshot_refuses_a_file_replaced_between_enumeration_and_hashing(tmp_path, monkeypatch):
    import tracebook.conformance.evidence as evidence

    source = _candidate(tmp_path)
    entries = evidence._iter_snapshot_entries

    def swapping_entries(root):
        for relative, path, metadata in entries(root):
            if relative == "README.md":
                other = root / "replacement"
                other.write_bytes(b"changed!!\n")
                other.replace(path)
            yield relative, path, metadata

    monkeypatch.setattr(evidence, "_iter_snapshot_entries", swapping_entries)
    with pytest.raises(ConformanceError, match="changed.*README.md"):
        candidate_snapshot_id(source)


def test_snapshot_reports_a_symlink_cycle_as_a_capture_error(tmp_path):
    source = _candidate(tmp_path)
    (source / "loop").symlink_to("loop")
    with pytest.raises(ConformanceError, match="symlink is broken: loop"):
        candidate_snapshot_id(source)


@pytest.mark.parametrize(
    "section, key, value",
    [
        (None, "schema_version", True),
        (None, "schema_version", 1.0),
        ("qualification", "seed", 42.0),
        ("qualification", "traces", 25.0),
        ("candidate", "name", " example/matcher "),
        ("candidate", "revision", "abc123 "),
        ("candidate", "snapshot_id", "sha256:+" + "a" * 63),
        ("candidate", "snapshot_id", "sha256:0_" + "a" * 62),
        ("candidate", "snapshot_id", "sha256:" + "１" * 64),
    ],
)
def test_plan_rejects_noncanonical_values_even_after_rehashing(tmp_path, section, key, value):
    path, plan = _plan(tmp_path)
    plan.pop("plan_id")
    node = plan[section] if section else plan
    node[key] = value
    plan["plan_id"] = _artifact_id(plan)
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ConformanceError):
        load_evidence_plan(path)


def test_plan_refuses_ambiguous_keys_before_any_candidate_or_workspace_check(tmp_path):
    path, _ = _plan(tmp_path)
    source = path.read_text(encoding="utf-8")
    path.write_text(source.replace('"seed": 42', '"seed": 0, "seed": 42'), encoding="utf-8")
    with pytest.raises(ConformanceError, match="duplicate JSON field 'seed'"):
        load_evidence_plan(path)


def test_verification_parses_the_exact_bytes_it_hashed(tmp_path, monkeypatch):
    path, plan = _plan(tmp_path)
    _write_pair(path, plan, _qualification(plan))
    original_open = Path.open
    reads = []

    def track_qualification_open(file, *args, **kwargs):
        if file.name == "qualification.json":
            reads.append(file)
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_qualification_open)
    assert verify_evidence_plan(path)["status"] == "qualified"
    assert reads == [
        path.parent / run["qualification_dir"] / "qualification.json" for run in plan["runs"]
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("suite.selection_version", True),
        ("suite.report.case_count", 3.0),
        ("suite.report.cases.0.report.operational_failure", True),
        ("campaign.schema_version", True),
        ("campaign.generator_version", 2.0),
        ("campaign.generated_events", 5000.0),
        ("campaign.candidate_runs", 25.0),
        ("campaign.profile.config.quantity_decimal_places", 12.0),
        ("campaign.failure", None),
        ("suite.report.cases.0.report.divergence", None),
    ],
)
def test_verify_compares_the_complete_typed_qualification_with_reference(tmp_path, field, value):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    node = payload
    *parents, leaf = field.split(".")
    for key in parents:
        node = node[int(key)] if isinstance(node, list) else node[key]
    if value is None:
        del node[leaf]
    else:
        node[leaf] = value
    _refresh_id(payload)
    _write_pair(plan_path, plan, payload)
    with pytest.raises(ConformanceError, match=f"reference workload.*{leaf}"):
        verify_evidence_plan(plan_path)


@pytest.mark.parametrize("field, value", [("version", " 1.2.3 "), ("unbound", "misleading")])
def test_verify_requires_the_adapter_metadata_projection(tmp_path, field, value):
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    payload["candidate_engine"][field] = value
    _refresh_id(payload)
    _write_pair(plan_path, plan, payload)
    with pytest.raises(ConformanceError, match="candidate metadata"):
        verify_evidence_plan(plan_path)


def test_reference_verification_tolerates_consistent_producer_versions_without_cache_drift(
    tmp_path,
):
    from tracebook.conformance.evidence import _reference_workload

    baseline = deepcopy(_reference_workload())
    plan_path, plan = _plan(tmp_path)
    payload = _qualification(plan)
    for case in payload["suite"]["report"]["cases"]:
        case["report"]["reference_engine"]["version"] = "older-producer"
    _refresh_id(payload)
    _write_pair(plan_path, plan, payload)
    assert verify_evidence_plan(plan_path)["status"] == "qualified"
    assert _reference_workload() == baseline
