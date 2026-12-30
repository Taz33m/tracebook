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


def test_source_comparison_fails_on_an_extra_or_changed_native_file(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    for tree in before, after:
        tree.mkdir()
        for name in "go.mod", "go.sum", "orderbook.go":
            (tree / name).write_text(name)
    old = before / "cmd" / "tracebook-adapter"
    old.mkdir(parents=True)
    (old / "main.go").write_text("draft")
    assert build.compare_sources(after, before) == 3
    (old / "extra.go").write_text("unexpected")
    with pytest.raises(ValueError, match="sources differ"):
        build.compare_sources(after, before)
    (old / "extra.go").unlink()
    (before / "orderbook.go").write_text("different")
    with pytest.raises(ValueError, match="sources differ"):
        build.compare_sources(after, before)


@pytest.fixture(scope="module")
def historical():
    if os.environ.get("TRACEBOOK_TEST_GESEQ_DRAFT") != "1":
        pytest.skip("set TRACEBOOK_TEST_GESEQ_DRAFT=1 after caching the archived adapter")
    with TemporaryDirectory(prefix="tracebook-geseq-draft-") as d:
        yield build.historical(Path(d) / "historical")


def test_verified_historical_process_and_source_denominators(historical):
    assert historical.lines == dict(
        translation=865, generated_runtime=0, trial_tests=130, generated_tests=0
    )
    with closing(historical.factory(ConformanceConfig())) as peer:
        assert peer.metadata.name == build.MODULE.removeprefix("github.com/")
        assert peer.metadata.version == build.DRAFT
        assert not peer.snapshot().books
