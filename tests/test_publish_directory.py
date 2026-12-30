"""Publication must leave all existing output and input directories intact."""

import os

import pytest

from tracebook.conformance._publish import publication_parent, publish_directory
from tracebook.conformance.model import ConformanceError


@pytest.mark.parametrize("bad_side", ["source", "destination"])
def test_publication_rejects_embedded_nul_before_native_rename(tmp_path, bad_side):
    source = tmp_path / "capture"
    target = tmp_path / "review"
    source.mkdir()
    marker = source / "marker"
    marker.write_text("original")

    def malformed(path):
        return path.with_name(path.name + chr(0) + "suffix")

    with publication_parent(tmp_path) as fd:
        with pytest.raises(ConformanceError, match="invalid output directory name"):
            publish_directory(
                malformed(source) if bad_side == "source" else source,
                malformed(target) if bad_side == "destination" else target,
                fd,
            )
    assert marker.read_text() == "original"
    assert not target.exists()


def test_publication_preserves_literal_backslashes_and_utf8(tmp_path):
    source = tmp_path / "capture"
    target = tmp_path / (r"review\x00" + " — Δ")
    source.mkdir()
    original = source.stat()
    with publication_parent(tmp_path) as fd:
        publish_directory(source, target, fd)
    assert not source.exists()
    assert os.path.samestat(target.stat(), original)
