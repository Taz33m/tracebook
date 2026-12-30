import json
import os
from pathlib import Path

import pytest

from integrations.scaffold_rust import capture
from integrations.scaffold_rust.build import checked_binary
from tracebook.conformance import AdapterProtocolError, ConformanceConfig, ExternalProcessAdapter
from tracebook.conformance.evidence import candidate_snapshot_id, load_evidence_plan
from tracebook.conformance.model import ConformanceError


def test_export_preserves_git_blob_bytes_and_executable_identity(tmp_path, monkeypatch):
    def git(checkout, *args):
        if args[0] == "ls-tree":
            assert args[-1] == capture.REVISION
            return b"100755 blob aaa\tsrc/test file\0"
        assert args == ("cat-file", "blob", "aaa")
        return b"a\0b\n"

    monkeypatch.setattr(capture, "_git", git)
    capture.export_pin(tmp_path, tmp_path)
    blob = tmp_path / "src/test file"
    assert blob.read_bytes() == b"a\0b\n"
    assert blob.stat().st_mode & 0o111


@pytest.mark.parametrize(
    "entry",
    [
        b"120000 blob a\tlink",
        b"160000 commit b\tsubmodule",
        b"100644 blob c\t../escape",
        b"100644 blob d\t.git/config",
        b"100644 blob e\t/absolute",
    ],
)
def test_export_rejects_non_regular_and_external_entries(entry, tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "_git", lambda *_: entry + b"\0")
    with pytest.raises(ConformanceError, match="unexpected matcher tree"):
        capture.export_pin(tmp_path, tmp_path)


def test_wrong_source_cannot_mint_a_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "export_pin", lambda _, root: (root / "wrong").touch())
    workspace = tmp_path / "workspace"
    with pytest.raises(ConformanceError, match="snapshot does not match"):
        capture.prepare(tmp_path, workspace)
    assert not workspace.exists()


@pytest.fixture
def checkout():
    if "TRACEBOOK_MATCHER_CHECKOUT" not in os.environ:
        pytest.skip("set TRACEBOOK_MATCHER_CHECKOUT for the local Git source trial")
    return Path(os.environ["TRACEBOOK_MATCHER_CHECKOUT"])


def test_both_exports_match_the_independent_source_pin(checkout, tmp_path):
    path = capture.prepare(checkout, tmp_path / "pair")
    _, plan = load_evidence_plan(path)
    assert plan["candidate"] == {
        "name": capture.ENGINE,
        "revision": capture.REVISION,
        "snapshot_id": capture.SNAPSHOT,
    }
    for run in plan["runs"]:
        tree = path.parent / run["candidate_root"]
        assert candidate_snapshot_id(tree) == capture.SNAPSHOT
        assert not (tree / ".cargo-ok").exists()


def test_stage_links_to_this_runs_tree_without_touching_it(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "Cargo.toml").write_bytes(b"example")
    snapshot = candidate_snapshot_id(candidate)
    monkeypatch.setattr(capture, "SNAPSHOT", snapshot)

    capture.stage_adapter(tmp_path)
    adapter = tmp_path / "adapter"
    manifest = (adapter / "Cargo.toml").read_bytes()
    assert b'matcher = { path = "../candidate" }' in manifest
    assert b"git =" not in manifest
    assert (adapter / "src/main.rs").read_bytes() == capture.render()["src/main.rs"]
    assert candidate_snapshot_id(candidate) == snapshot
    with pytest.raises(FileExistsError):
        capture.stage_adapter(tmp_path)


def test_changed_capture_stops_before_adapter_generation(tmp_path):
    (tmp_path / "candidate").mkdir()
    with pytest.raises(ConformanceError, match="no longer matches"):
        capture.stage_adapter(tmp_path)
    assert not (tmp_path / "adapter").exists()


@pytest.fixture
def compiled(tmp_path):
    root = tmp_path / "run with spaces"
    target = root / "cache/cargo"
    target.mkdir(parents=True)
    binary = target / "tracebook-adapter"
    binary.touch()

    def artifact(name, directory, source, executable=None):
        crate = root / directory
        return {
            "reason": "compiler-artifact",
            "target": {"name": name, "src_path": str(crate / source)},
            "package_id": "path+" + crate.as_uri() + "#" + name,
            "manifest_path": str(crate / "Cargo.toml"),
            "fresh": False,
            "executable": executable,
        }

    return (
        root,
        target,
        [
            artifact("matcher", "candidate", "src/lib.rs"),
            artifact("tracebook-adapter", "adapter", "src/main.rs", str(binary)),
        ],
    )


def checked(compiled):
    root, target, records = compiled
    return checked_binary(root, target, "\n".join(json.dumps(row) for row in records))


@pytest.mark.parametrize("fault", ["cache", "git", "other-run", "manifest", "absent", "duplicate"])
def test_wrong_cargo_source_cannot_claim_the_plan(compiled, fault):
    root, _, records = compiled
    engine = records[0]
    if fault == "cache":
        engine["fresh"] = True
    elif fault == "git":
        engine["package_id"] = f"git+matcher#{capture.REVISION}"
    elif fault == "other-run":
        engine["target"]["src_path"] = str(root.parent / "other/candidate/src/lib.rs")
    elif fault == "manifest":
        engine["manifest_path"] = str(root / "Cargo.toml")
    elif fault == "absent":
        records.pop(0)
    else:
        records.append(engine)
    with pytest.raises(ConformanceError, match="matcher"):
        checked(compiled)


def test_binary_must_come_from_the_same_build(compiled):
    root, target, records = compiled
    assert checked(compiled) == target / "tracebook-adapter"
    stale = root / "stale"
    stale.touch()
    records[1]["executable"] = str(stale)
    with pytest.raises(ConformanceError, match="outside this build"):
        checked(compiled)


def test_failed_build_discards_only_its_private_target(tmp_path, monkeypatch):
    from integrations.scaffold_rust import build

    run = tmp_path / "run-1"
    for name in ("cache", "adapter", "build"):
        (run / name).mkdir(parents=True)
    existing = run / "cache/preserve"
    existing.touch()

    def interrupted(args, *, env, **kwargs):
        assert "--offline" in args
        assert env["TRACEBOOK_CANDIDATE_REVISION"] == capture.REVISION
        assert env["TRACEBOOK_CANDIDATE_SNAPSHOT"] == capture.SNAPSHOT
        assert Path(env["CARGO_TARGET_DIR"]).parent == run / "cache"
        raise TimeoutError

    monkeypatch.setattr(build.shutil, "which", lambda _: "cargo")
    monkeypatch.setattr(build.subprocess, "run", interrupted)
    with pytest.raises(TimeoutError):
        build.compile_pinned(run, capture.REVISION, capture.SNAPSHOT)
    assert list((run / "cache").iterdir()) == [existing]
    assert not list((run / "build").iterdir())


def test_matching_inputs_must_belong_to_the_final_binary(tmp_path):
    from integrations.scaffold_rust.build import check_inputs

    run = tmp_path / "capture with spaces"
    binary = tmp_path / "app"
    deps = [
        "candidate/src/lib.rs",
        "candidate/src/book/matching.rs",
        "candidate/src/book/snapshot.rs",
        "adapter/src/engine.rs",
        "adapter/src/main.rs",
    ]
    sources = " ".join(str(run / dep).replace(" ", "\\ ") for dep in deps)
    dep_info = binary.with_suffix(".d")
    dep_info.write_text(f"app: {sources}\n", encoding="utf-8")
    check_inputs(run, binary)
    wrong = sources.replace("candidate/src/book/matching.rs", "candidate/src/book/matching.rs.bak")
    dep_info.write_text(f"app: {wrong}\nother: {sources}\n", encoding="utf-8")
    with pytest.raises(ConformanceError, match="matching.rs"):
        check_inputs(run, binary)


def test_source_change_during_compile_stops_before_startup(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    monkeypatch.setattr(capture, "SNAPSHOT", candidate_snapshot_id(candidate))

    def contaminate(run, revision, snapshot):
        (candidate / "changed").touch()
        return run / "build/never-launch"

    monkeypatch.setattr(capture, "compile_pinned", contaminate)
    identity = capture.PinnedCandidateIdentity(capture.ENGINE, capture.REVISION, capture.SNAPSHOT)
    with pytest.raises(ConformanceError, match="no longer matches"):
        capture.qualify_run(tmp_path, identity, {})
    assert not (tmp_path / "qualification").exists()


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_RUST_CAPTURE") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_RUST_CAPTURE=1 for two complete offline builds",
)
def test_pinned_trial_builds_twice_and_validates_every_bundle_byte(tmp_path, checkout):
    workspace = tmp_path / "matcher trial"
    path = capture.trial(checkout, workspace)
    manifest = json.loads(path.read_bytes())
    assert manifest["status"] == "qualified"
    assert manifest["equality"]["artifact_bytes"]
    assert len(manifest["runs"]) == 2
    for record in manifest["runs"]:
        run = path.parent / "runs" / record["run_id"]
        assert record["candidate_engine"]["revision"] == capture.REVISION
        assert record["candidate_engine"]["snapshot_id"] == capture.SNAPSHOT
        assert not list((run / "cache").iterdir())
        receipt = json.loads((run / "build/compile-inputs.json").read_bytes())
        assert receipt["snapshot_id"] == capture.SNAPSHOT
        assert "candidate/src/book/matching.rs" in receipt["checked_dependencies"]

    assert capture.recheck(workspace) == path
    # Real retained binaries must reject an expectation from a different tree.
    binary = workspace / "runs/run-2/build/tracebook-adapter"
    other = capture.PinnedCandidateIdentity(capture.ENGINE, capture.REVISION, "sha256:" + "0" * 64)
    with pytest.raises(AdapterProtocolError, match="candidate snapshot_id does not match"):
        ExternalProcessAdapter([str(binary)], ConformanceConfig(), expected_identity=other)
    saved_manifest = path.read_bytes()
    binary.write_bytes(b"stale binary")
    with pytest.raises(ConformanceError, match="run-2 build"):
        capture.recheck(workspace)
    assert path.read_bytes() == saved_manifest
    (workspace / "runs/run-1/candidate/src/lib.rs").write_bytes(b"changed source")
    with pytest.raises(ConformanceError, match="run-1 candidate tree changed"):
        capture.recheck(workspace)


@pytest.mark.parametrize(
    "changed", ["build/tracebook-adapter", "adapter/Cargo.lock", "adapter/src/engine.rs"]
)
def test_local_build_pins_detect_translation_dependency_and_binary_drift(tmp_path, changed):
    from integrations.scaffold_rust.build import Build, file_digest

    binary = tmp_path / "build/tracebook-adapter"
    binary.parent.mkdir()
    binary.write_bytes(b"executable")
    binary.chmod(0o700)
    adapter = tmp_path / "adapter"
    (adapter / "src").mkdir(parents=True)
    (adapter / "Cargo.lock").write_bytes(b"locked")
    (adapter / "src/engine.rs").write_bytes(b"source")
    compiled = Build(binary, file_digest(binary), candidate_snapshot_id(adapter))
    compiled.verify()
    (tmp_path / changed).write_bytes(b"new contents")
    with pytest.raises(ConformanceError, match="changed"):
        compiled.verify()


def test_read_only_receipt_check_rejects_drift_and_relabeling(tmp_path):
    from integrations.scaffold_rust.build import Build, file_digest, verify_receipt

    binary = tmp_path / "build/tracebook-adapter"
    binary.parent.mkdir()
    binary.write_bytes(b"never executed")
    binary.chmod(0o700)
    adapter = tmp_path / "adapter"
    (adapter / "src").mkdir(parents=True)
    (adapter / "src/engine.rs").write_bytes(b"source")
    (adapter / "Cargo.lock").write_bytes(b"lock")
    build = Build(binary, file_digest(binary), candidate_snapshot_id(adapter))
    path = binary.with_name("compile-inputs.json")
    receipt = build.receipt(capture.REVISION, capture.SNAPSHOT)
    path.write_bytes(receipt)
    assert verify_receipt(tmp_path, capture.REVISION, capture.SNAPSHOT) == build
    with pytest.raises(ConformanceError, match="compile-inputs"):
        verify_receipt(tmp_path, "wrong-revision", capture.SNAPSHOT)
    binary.chmod(0o600)
    with pytest.raises(ConformanceError, match="not executable"):
        build.verify()
    with pytest.raises(ConformanceError, match="not executable"):
        verify_receipt(tmp_path, capture.REVISION, capture.SNAPSHOT)
    binary.chmod(0o700)
    binary.write_bytes(b"stale")
    with pytest.raises(ConformanceError, match="compile-inputs"):
        verify_receipt(tmp_path, capture.REVISION, capture.SNAPSHOT)
    assert path.read_bytes() == receipt
