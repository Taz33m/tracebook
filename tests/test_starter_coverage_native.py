import os
from pathlib import Path

import pytest

from integrations.starter_coverage.__main__ import describe
from integrations.starter_coverage.native import native_engine
from integrations.starter_coverage.study import compare_sets, measure
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold.checks import cases, fixtures
from tracebook.scaffold.doctor import diagnose
from tracebook.scaffold.project import publish

pytestmark = pytest.mark.skipif(
    os.getenv("TRACEBOOK_TEST_GO_NATIVE") != "1", reason="requires cached pinned Go modules"
)


@pytest.fixture(scope="module")
def intrepid():
    with native_engine() as factory:
        yield factory


@pytest.fixture(scope="module")
def crypton():
    with native_engine(crypton=True) as factory:
        yield factory


def test_complete_control_matrix_reproduces_on_pinned_intrepid(intrepid):
    live = compare_sets(intrepid)
    assert live["engine"] == dict(name="intrepidkarthi/orderbook", version="v0.26.0", language="Go")
    guide = Path(__file__).resolve().parents[1] / "docs" / "starter-coverage.md"
    assert f"```text\n{describe(live)}\n```" in guide.read_text(encoding="utf-8")
    dry = compare_sets(ReferenceEngineAdapter)
    for key in ("groups", "excluded", "evidence", "canonical_trace_sha256"):
        assert live[key] == dry[key]


@pytest.mark.parametrize("binding", ["intrepid", "crypton"])
def test_new_traces_keep_existing_native_differences_visible(binding, request, tmp_path):
    root = publish(tmp_path / "starter", fixtures(extended=True))
    factory = request.getfixturevalue(binding)
    standard = diagnose(root, factory)
    larger = diagnose(root, factory, extended=True)
    assert not larger["errors"]
    assert standard["checks"] == larger["checks"][:11]
    assert len(larger["checks"]) == 21
    assert all(row["status"] == "pass" for row in larger["checks"][11:])
    failed = {row["name"] for row in larger["checks"] if row["status"] != "pass"}
    assert failed == ({"cross-buy", "cross-replace"} if binding == "crypton" else set())


def test_do_not_attribute_an_existing_native_price_difference_to_an_injected_fault(crypton):
    with pytest.raises(ValueError, match="unclean baseline for cross-buy"):
        measure(cases(), crypton)
