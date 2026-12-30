"""Compare independent captures against the canonical qualification contract."""

import json
import os

import pytest

from tracebook.conformance.evidence import (
    MANIFEST_FILENAME,
    prepare_evidence_workspace,
    write_evidence_manifest,
)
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
