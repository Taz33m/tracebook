import os

import pytest

from integrations.starter_coverage.holdout import challenges
from integrations.starter_coverage.native import native_engine
from integrations.starter_coverage.study import measure
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.scaffold.checks import cases

pytestmark = pytest.mark.skipif(
    os.getenv("TRACEBOOK_TEST_GO_NATIVE") != "1", reason="requires cached pinned Go modules"
)


@pytest.fixture(scope="module")
def intrepid():
    with native_engine() as factory:
        yield factory


@pytest.mark.parametrize("inputs", [cases, challenges])
def test_effects_reproduce_on_pinned_intrepid(intrepid, inputs):
    checks = inputs()
    live = measure(checks, intrepid)
    assert live["engine"] == dict(name="intrepidkarthi/orderbook", version="v0.26.0", language="Go")
    dry = measure(checks, ReferenceEngineAdapter)
    for key in ("binding", "runtime", "excluded", "evidence"):
        assert live[key] == dry[key]
