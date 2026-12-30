"""The geseq experiment is optional and uses only previously downloaded modules."""

from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from integrations.scaffold_go.geseq import build
from tracebook.conformance import ConformanceConfig
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.go import render


def test_trial_reuses_every_generated_go_file_other_than_the_translation():
    generated = render()
    files = build.starter_sources()
    assert files["engine.go"] != generated.pop("engine.go")
    generated.pop("go.mod")
    assert generated.items() <= files.items()
    assert fixtures(extended=True).items() <= files.items()
    assert build.VERSION.encode() in files["go.mod"]
    assert build.REVISION.encode() in files["engine.go"]
    assert build.source_lines(files) == {
        "translation": 174,
        "generated_runtime": 1186,
        "generated_tests": 945,
        "trial_tests": 165,
    }


@pytest.fixture(scope="module")
def starter():
    if os.environ.get("TRACEBOOK_TEST_GESEQ") != "1":
        pytest.skip("set TRACEBOOK_TEST_GESEQ=1 after caching the pinned Go modules")
    with TemporaryDirectory(prefix="tracebook-geseq-") as d:
        yield build.starter(Path(d) / "starter")


def test_process_reports_pinned_native_identity(starter):
    with closing(starter.factory(ConformanceConfig())) as peer:
        assert peer.metadata.name == "geseq/orderbook"
        assert peer.metadata.revision == build.REVISION
        assert peer.metadata.version == build.VERSION
        assert not peer.snapshot().books
