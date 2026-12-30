"""Compare independent captures against the canonical qualification contract."""

import json
import os

import pytest

from tracebook.conformance.evidence import (
    MANIFEST_FILENAME,
    prepare_evidence_workspace,
    write_evidence_manifest,
)
from tracebook.conformance.evidence_diff import load_capture
from tracebook.conformance.model import ConformanceError
from tests.test_conformance_evidence import _candidate, _qualification, _write_pair


def _capture(parent, revision="before", *, engine="price-time", name="example/matcher"):
    parent.mkdir()
    source = _candidate(parent)
    (source / "src/engine.txt").write_text(engine)
    path = prepare_evidence_workspace(
        source, parent / "packet", candidate_name=name, candidate_revision=revision
    )
    plan = json.loads(path.read_bytes())
    _write_pair(path, plan, _qualification(plan))
    return path


@pytest.mark.parametrize("concurrent", [True, False])
def test_manifest_publication_cannot_leave_a_partial_or_clobber_another_writer(
    tmp_path, monkeypatch, concurrent
):
    path = _capture(tmp_path / "before")
    output = path.parent / MANIFEST_FILENAME
    original_files = set(path.parent.iterdir())
    link = os.link

    def interrupted(source, target):
        assert json.loads(source.read_bytes())["status"] == "qualified"
        assert not output.exists()
        if concurrent:
            output.write_bytes(b"winner")
            link(source, target)
        raise OSError("interrupted")

    monkeypatch.setattr(os, "link", interrupted)
    with pytest.raises(ConformanceError, match="already exists" if concurrent else "interrupted"):
        write_evidence_manifest(path)
    if concurrent:
        assert output.read_bytes() == b"winner"
        original_files.add(output)
    assert set(path.parent.iterdir()) == original_files


def test_existing_manifest_is_recomputed_without_rewriting_the_capture(tmp_path):
    from tracebook.conformance.evidence import verify_evidence_manifest

    path = _capture(tmp_path / "before")
    saved = write_evidence_manifest(path, "accepted.json")
    before = saved.read_bytes()
    assert verify_evidence_manifest(saved) == json.loads(before)
    assert saved.read_bytes() == before
    assert not (path.parent / MANIFEST_FILENAME).exists()
    (path.parent / "runs/run-2/candidate/README.md").write_bytes(b"changed")
    with pytest.raises(ConformanceError, match="run-2 candidate tree changed"):
        verify_evidence_manifest(saved)


def test_saved_manifest_cannot_override_fresh_verification_with_rehashed_claims(tmp_path):
    from tracebook.conformance.evidence import _content_id, _json_bytes, verify_evidence_manifest

    path = _capture(tmp_path / "before")
    saved = write_evidence_manifest(path)
    forged = json.loads(saved.read_bytes())
    forged.pop("manifest_id")
    forged["equality"]["artifact_bytes"] = 1
    forged["manifest_id"] = _content_id(forged)
    saved.write_bytes(_json_bytes(forged))
    with pytest.raises(ConformanceError, match="equality.artifact_bytes"):
        verify_evidence_manifest(saved)


def test_explicit_inputs_and_independent_capture_pins(tmp_path):
    path = _capture(tmp_path / "baseline")
    snapshot = json.loads(path.read_bytes())["candidate"]["snapshot_id"]
    fresh = load_capture(path.parent, revision="before", snapshot=snapshot)
    assert not fresh.saved
    assert not (path.parent / MANIFEST_FILENAME).exists()
    custom = write_evidence_manifest(path, "receipt.json")
    checked = load_capture(custom, revision="before", manifest_id=fresh.manifest["manifest_id"])
    assert checked.saved and checked.qualification == fresh.qualification
    for pins in (
        {"revision": "wrong"},
        {"snapshot": "sha256:" + "0" * 64},
        {"manifest_id": "sha256:" + "1" * 64},
    ):
        with pytest.raises(ConformanceError, match="requested"):
            load_capture(path, **{"revision": "before", **pins})


def test_workspace_and_plan_never_ignore_a_stale_default_receipt(tmp_path):
    path = _capture(tmp_path / "baseline")
    (path.parent / MANIFEST_FILENAME).write_text("{}")
    for source in (path.parent, path):
        with pytest.raises(ConformanceError, match="saved manifest differs"):
            load_capture(source, revision="before")
    with pytest.raises(ConformanceError, match="real evidence manifest"):
        load_capture(path.parent / "missing.json", revision="before")


def test_source_delta_tracks_modes_and_link_changes_without_exposing_contents(tmp_path):
    from tracebook.conformance.evidence_diff import source_changes

    before = load_capture(_capture(tmp_path / "first"), revision="before")
    source = _candidate(tmp_path)
    (source / "README.md").chmod(0o755)
    (source / "src/engine.txt").unlink()
    (source / "src/new.txt").write_bytes(b"private engine")
    (source / "link").symlink_to("src/new.txt")
    path = prepare_evidence_workspace(
        source, tmp_path / "second", candidate_name="example/matcher", candidate_revision="after"
    )
    plan = json.loads(path.read_bytes())
    _write_pair(path, plan, _qualification(plan))
    after = load_capture(path, revision="after")
    changes = source_changes(before, after)
    assert [(c["path"], c["change"]) for c in changes] == [
        ("README.md", "modified"),
        ("link", "added"),
        ("src/engine.txt", "removed"),
        ("src/new.txt", "added"),
    ]
    assert changes[0]["baseline"]["sha256"] == changes[0]["candidate"]["sha256"]
    assert changes[0]["candidate"]["kind"] == "file-executable"
    assert changes[1]["candidate"]["kind"] == "symlink"
    assert "private engine" not in json.dumps(changes)


def test_same_revision_does_not_imply_same_source_or_independent_inputs(tmp_path):
    from tracebook.conformance.evidence_diff import compare_captures

    first = load_capture(_capture(tmp_path / "a"), revision="before")
    second = load_capture(_capture(tmp_path / "b", engine="changed"), revision="before")
    diff = compare_captures(first, second)
    assert diff["changed_identity_fields"] == ["snapshot_id"]
    assert "same revision" in diff["warnings"][0]
    assert diff["source_changes"][0]["path"] == "src/engine.txt"
    with pytest.raises(ConformanceError, match="distinct"):
        compare_captures(first, first)
    other = load_capture(_capture(tmp_path / "c", name="other"), revision="before")
    with pytest.raises(ConformanceError, match="names differ"):
        compare_captures(first, other)


def test_new_revision_with_identical_source_is_labeled_separately(tmp_path):
    from tracebook.conformance.evidence_diff import compare_captures

    first = load_capture(_capture(tmp_path / "a"), revision="before")
    second = load_capture(_capture(tmp_path / "b", "after"), revision="after")
    report = compare_captures(first, second)
    assert report["source_changes"] == []
    assert report["changed_identity_fields"] == ["revision"]
    assert report["baseline"]["qualification_id"] != report["candidate"]["qualification_id"]
    assert "identical captured source" in report["warnings"][0]
    assert str(tmp_path) not in json.dumps(report)


def test_unfinished_captures_report_the_missing_run_or_publication_marker(tmp_path):
    import shutil

    path = _capture(tmp_path / "a")
    run = path.parent / "runs/run-2/qualification"
    (run / ".tracebook-campaign-reservation").touch()
    with pytest.raises(ConformanceError, match="run-2 qualification publication is incomplete"):
        load_capture(path, revision="before")
    shutil.rmtree(run)
    with pytest.raises(ConformanceError, match="run-2 qualification is missing"):
        load_capture(path, revision="before")


def test_incomplete_first_run_cannot_hide_a_changed_second_source(tmp_path):
    import shutil

    path = _capture(tmp_path / "a")
    shutil.rmtree(path.parent / "runs/run-1/qualification")
    (path.parent / "runs/run-2/candidate/README.md").unlink()
    with pytest.raises(ConformanceError, match="run-2 candidate tree changed"):
        load_capture(path, revision="before")


def _stopped(parent, *, generated=False, second=False, protocol=False, shutdown=False):
    import shutil
    from dataclasses import replace
    from tracebook.conformance import (
        EngineMetadata,
        Outcome,
        ReferenceEngineAdapter,
        run_qualification,
        write_qualification_artifacts,
    )

    path = _capture(parent, "after", engine="different")
    plan = json.loads(path.read_bytes())
    target = path.parent / plan["runs"][int(second)]["qualification_dir"]
    shutil.rmtree(target)
    if not second:
        shutil.rmtree(path.parent / plan["runs"][1]["qualification_dir"])

    class Diverging(ReferenceEngineAdapter):
        def __init__(self, config):
            super().__init__(config)
            self.metadata = EngineMetadata(**plan["candidate"], language="Rust", version="1.2.3")

        def close(self):
            if shutdown and getattr(self, "generated_run", True):
                raise RuntimeError("shutdown unavailable")

        def apply(self, event, index):
            observation = super().apply(event, index)
            self.generated_run = event.symbol != "TEST"
            if shutdown:
                return observation
            trigger = (
                event.symbol != "TEST"
                if generated
                else event.symbol == "TEST" and event.owner == 10
            )
            if trigger:
                if protocol:
                    raise RuntimeError("candidate unavailable")
                return replace(observation, outcome=Outcome("rejected", "INVALID_ORDER"))
            return observation

    result = run_qualification(Diverging, seed=42)
    assert not result.qualified
    write_qualification_artifacts(result, target)
    return path


@pytest.mark.parametrize("second", [False, True])
def test_recorded_failure_is_diagnostic_only_and_never_earns_a_manifest(tmp_path, second):
    path = _stopped(tmp_path / "failed", second=second)
    capture = load_capture(path, revision="after")
    assert capture.manifest is None
    assert capture.failed_run == ("run-2" if second else "run-1")
    with pytest.raises(ConformanceError, match="not qualified"):
        write_evidence_manifest(path)
    assert not (path.parent / MANIFEST_FILENAME).exists()


def test_failed_capture_cannot_ignore_a_modified_projection(tmp_path):
    path = _stopped(tmp_path / "failed")
    (path.parent / "runs/run-1/qualification/suite.json").write_text("{}")
    with pytest.raises(ConformanceError, match="inconsistent suite.json"):
        load_capture(path, revision="after")


def test_case_deltas_are_directional_and_locate_the_recorded_event(tmp_path):
    from tracebook.conformance.evidence_diff import compare_captures

    passed = load_capture(_capture(tmp_path / "clean"), revision="before")
    failed = load_capture(_stopped(tmp_path / "failed"), revision="after")
    diff = compare_captures(passed, failed)
    assert not diff["both_verified"] and diff["exit_code"] == 1
    assert diff["candidate"]["manifest_id"] is None
    assert diff["candidate"]["status"] == "recorded-failure"
    lifecycle, ticks, deep = diff["fixed_cases"]
    assert lifecycle["name"] == "fifo-lifecycle"
    assert lifecycle["transition"] == "new-drift"
    assert lifecycle["candidate"]["divergence"]["event_index"] == 1
    assert lifecycle["candidate"]["divergence"]["category"] == "outcome"
    assert ticks["transition"] == "both-matched"
    assert deep["event_count"] == deep["baseline"]["compared_events"]
    reverse = compare_captures(failed, passed)
    assert reverse["fixed_cases"][0]["transition"] == "drift-no-longer-observed"
    assert not reverse["both_verified"]


def test_adapter_failure_is_never_attributed_to_changed_matching_semantics(tmp_path):
    from tracebook.conformance.evidence_diff import compare_captures

    passed = load_capture(_capture(tmp_path / "clean"), revision="before")
    failed = load_capture(_stopped(tmp_path / "failed", protocol=True), revision="after")
    diff = compare_captures(passed, failed)
    assert diff["exit_code"] == 2
    assert diff["fixed_cases"][0]["transition"] == "operational-error"


def test_generated_failure_recomputes_prefix_coverage_and_reduction_artifacts(tmp_path):
    path = _stopped(tmp_path / "generated", generated=True)
    result = load_capture(path, revision="after")
    assert result.manifest is None
    campaign = result.qualification["campaign"]
    assert campaign["completed_traces"] == 1
    assert campaign["semantic_coverage"]["compared_events"] == 1
    root = path.parent / "runs/run-1/qualification"
    (root / "failure/minimized.jsonl").write_bytes(b"{}")
    with pytest.raises(ConformanceError, match="inconsistent failure artifact"):
        load_capture(path, revision="after")


def test_generated_shutdown_failure_can_reduce_to_the_empty_trace(tmp_path):
    path = _stopped(tmp_path / "shutdown", shutdown=True)
    result = load_capture(path, revision="after")
    campaign = result.qualification["campaign"]
    assert campaign["failure"]["minimized_event_count"] == 0
    assert campaign["traces"][0]["divergence"]["kind"] == "adapter_close_error"


def test_generated_failure_disallows_substituted_seed_even_after_rehash(tmp_path):
    from tests.test_conformance_evidence import _refresh_id

    path = _stopped(tmp_path / "generated", generated=True)
    file = path.parent / "runs/run-1/qualification/qualification.json"
    report = json.loads(file.read_bytes())
    report["campaign"]["traces"][0]["seed"] = 0
    _refresh_id(report)
    file.write_text(json.dumps(report))
    with pytest.raises(ConformanceError, match="seed"):
        load_capture(path, revision="after")


def test_early_stop_does_not_invent_matches_or_capability_regressions(tmp_path):
    from tracebook.conformance.evidence_diff import compare_captures

    passed = load_capture(_capture(tmp_path / "clean"), revision="before")
    failed = load_capture(_stopped(tmp_path / "failed", generated=True), revision="after")
    diff = compare_captures(passed, failed)
    rows = diff["generated_traces"]
    assert len(rows) == 25
    assert rows[0]["transition"] == "new-drift"
    assert rows[0]["candidate"]["compared_events"] == 1
    assert all(r["transition"] == "not-compared" for r in rows[1:])
    assert all(r["candidate"]["status"] == "not-run" for r in rows[1:])
    assert diff["coverage"]["shared_events"] == 1
    assert not diff["coverage"]["same_prefix"]
    assert len(diff["coverage"]["capabilities"]) == 10
    assert (failed.root / diff["candidate"]["reproducer"]["file"]).is_file()
    assert diff["baseline"]["reproducer"] is None


def test_both_stopped_preserve_the_planned_inventory_without_fabricating_observations(tmp_path):
    from tracebook.conformance.evidence_diff import compare_captures

    left = load_capture(_stopped(tmp_path / "a", generated=True), revision="after")
    right = load_capture(_stopped(tmp_path / "b", generated=True), revision="after")
    diff = compare_captures(left, right)
    assert diff["generated_traces"][0]["transition"] == "same-drift"
    tail = diff["generated_traces"][-1]
    assert tail["index"] == 25
    assert tail["baseline"]["status"] == tail["candidate"]["status"] == "not-run"
    assert diff["coverage"]["same_prefix"]
    assert not diff["both_verified"]


def _args(left, right):
    return [
        "evidence-diff",
        str(left),
        str(right),
        "--baseline-revision",
        "before",
        "--candidate-revision",
        "after",
    ]


def test_cli_compares_two_independently_pinned_inputs_read_only(tmp_path, capsys):
    from tracebook.conformance.cli import main

    left = _capture(tmp_path / "a")
    right = _capture(tmp_path / "b", "after", engine="new")
    manifest = write_evidence_manifest(left)
    args = _args(manifest, right.parent) + [
        "--baseline-manifest-id",
        json.loads(manifest.read_bytes())["manifest_id"],
        "--candidate-snapshot",
        json.loads(right.read_bytes())["candidate"]["snapshot_id"],
        "--json",
    ]
    assert main(args) == 0
    original = capsys.readouterr().out
    result = json.loads(original)
    assert result["artifact_type"] == "tracebook.conformance.evidence-diff"
    assert result["both_verified"] and result["coverage"]["shared_events"] == 5000
    assert result["baseline"]["saved_manifest_checked"]
    assert not result["candidate"]["saved_manifest_checked"]
    assert main(args) == 0
    assert capsys.readouterr().out == original
    assert not (right.parent / MANIFEST_FILENAME).exists()


def test_cli_reports_both_rejections_without_inventing_a_comparison(tmp_path, capsys):
    from tracebook.conformance.cli import main

    left = _capture(tmp_path / "a", revision="stale")
    right = _capture(tmp_path / "b", "after")
    (right.parent / "runs/run-2/candidate/README.md").unlink()
    assert main(_args(left, right) + ["--json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert "stale" in result["errors"]["baseline"]
    assert "run-2 candidate tree changed" in result["errors"]["candidate"]
    assert not result["both_verified"]
    assert "fixed_cases" not in result


def test_cli_needs_each_revision_pin(tmp_path, capsys):
    from tracebook.conformance.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["evidence-diff", str(tmp_path), str(tmp_path)])
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "--baseline-revision" in stderr and "--candidate-revision" in stderr


def test_terminal_summary_identifies_the_stopped_trace_and_available_reproducer(tmp_path, capsys):
    from tracebook.conformance.cli import main

    left = _capture(tmp_path / "a")
    right = _stopped(tmp_path / "b", generated=True)
    assert main(_args(left, right)) == 1
    output = capsys.readouterr().out
    assert "unverified failure in run-1" in output
    assert "24 not compared" in output
    assert "Trace 1  seed 2949826092126892291  new drift" in output
    assert "candidate event 1  outcome" in output
    assert "$.observation.outcome.reason" in output
    assert "1 event  1/10 capabilities" in output
    assert "runs/run-1/qualification/reduced.jsonl" in output
    assert "Coverage counts describe different lengths" in output


def test_terminal_escapes_untrusted_metadata_and_distinguishes_receipt_checks(tmp_path, capsys):
    from tracebook.conformance.cli import main

    name = "matcher\n\x1b[31mFake result"
    left = _capture(tmp_path / "a", name=name)
    right = _capture(tmp_path / "b", "after", name=name)
    write_evidence_manifest(left)
    assert main(_args(left, right)) == 0
    output = capsys.readouterr().out
    assert name not in output and "\x1b" not in output
    assert "verified with saved manifest" in output
    assert "verified from plan" in output
    assert "25/25 both matched" in output
    assert "10/10 capabilities" in output


def test_archived_diff_preserves_pins_and_is_identical_to_json_stdout(tmp_path, capsys):
    from tracebook.conformance.cli import main
    from tracebook.conformance.evidence import _content_id

    left = _capture(tmp_path / "a")
    right = _stopped(tmp_path / "b", generated=True)
    output = tmp_path / "review/diff.json"
    args = _args(left.parent, right) + ["--output", str(output), "--json"]
    assert main(args) == 1
    assert output.read_bytes() == capsys.readouterr().out.encode()
    result = json.loads(output.read_bytes())
    assert result["pins"] == {
        "baseline": {"revision": "before"},
        "candidate": {"revision": "after"},
    }
    assert result.pop("diff_id") == _content_id(result)
    original = output.read_bytes()
    assert main(args) == 2
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == original


def test_output_cannot_write_into_either_capture_through_a_parent_symlink(tmp_path, capsys):
    from tracebook.conformance.cli import main

    left = _capture(tmp_path / "a")
    right = _capture(tmp_path / "b", "after")
    alias = tmp_path / "indirect"
    alias.symlink_to(right.parent / "runs/run-2/candidate", target_is_directory=True)
    for destination in (left.parent / "review.json", alias / "subdir/report.json"):
        assert main(_args(left.parent, right) + ["--output", str(destination)]) == 2
        assert "outside both capture roots" in capsys.readouterr().err
        assert not destination.exists()
    assert not (alias / "subdir").exists()


def test_rejected_inputs_never_publish_a_comparison(tmp_path, capsys):
    from tracebook.conformance.cli import main

    left = _capture(tmp_path / "a")
    right = _capture(tmp_path / "b", "stale")
    destination = tmp_path / "review/diff.json"
    assert main(_args(left, right) + ["--output", str(destination)]) == 2
    assert "candidate verification failed" in capsys.readouterr().err
    assert not destination.parent.exists()


def test_unresolvable_output_path_is_an_operation_error(tmp_path, capsys):
    from tracebook.conformance.cli import main

    left = _capture(tmp_path / "a")
    right = _capture(tmp_path / "b", "after")
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    assert main(_args(left, right) + ["--output", str(loop / "report.json")]) == 2
    assert "Conformance operation failed" in capsys.readouterr().err


def test_documented_review_runs_two_real_pinned_git_captures(tmp_path):
    """Exercise the entire walkthrough with Git, external stdio and one stopped pair."""
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    guide = (repo / "docs/evidence-diff.md").read_text(encoding="utf-8")
    example = guide.split("```python\n", 1)[1].split("\n```", 1)[0]
    env = dict(os.environ, TMPDIR=str(tmp_path), PYTHONPATH=str(repo / "src"))
    completed = subprocess.run(
        [sys.executable, "-c", example],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 1, completed.stderr
    assert "24 not compared" in completed.stdout, completed.stderr
    (root,) = tmp_path.glob("tracebook-review-*")
    review = json.loads((root / "review.json").read_bytes())
    assert review["baseline"]["status"] == "verified"
    assert review["candidate"]["status"] == "recorded-failure"
    assert [item["path"] for item in review["source_changes"]] == ["engine.py"]
    assert all(case["transition"] == "both-matched" for case in review["fixed_cases"])
    assert review["generated_traces"][0]["candidate"]["divergence"]["event_index"] == 1
    reduced = root / "after" / review["candidate"]["reproducer"]["file"]
    assert json.loads(reduced.read_bytes())["symbol"] == "ALPHA"


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("generated", [True, False])
def test_stopped_capture_cannot_satisfy_a_manifest_pin(tmp_path, side, generated, capsys):
    from tracebook.conformance.cli import main

    stopped = _stopped(tmp_path / "stopped", generated=generated)
    good = _capture(tmp_path / "good")
    args = _args(good, stopped)
    if side == "baseline":
        args[1], args[2] = args[2], args[1]
        args[4], args[6] = args[6], args[4]
    dest = tmp_path / "output.json"
    assert (
        main(
            args + [f"--{side}-manifest-id", "sha256:" + "a" * 64, "--json", "--output", str(dest)]
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)
    assert "cannot verify requested manifest ID" in result["errors"][side]
    assert not dest.exists() and not result["both_verified"]
    assert "fixed_cases" not in result and "diff_id" not in result
