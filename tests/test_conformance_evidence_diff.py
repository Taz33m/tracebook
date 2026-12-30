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
