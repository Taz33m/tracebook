"""Boundary checks against an unmodified PythonMatchingEngine checkout."""

import os

import pytest

from tracebook.conformance.model import ConformanceConfig, BookSnapshot
from tracebook.core.order import OrderSide, OrderType
from tracebook.events import MarketEvent

pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_PYTHON_NATIVE") != "1",
    reason="requires the pinned PythonMatchingEngine checkout",
)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.syspath_prepend(os.environ["PYTHON_MATCHING_ENGINE_PATH"])
    from integrations.scaffold_python.engine import Engine

    return Engine(ConformanceConfig())


def new(identifier, quantity, side=OrderSide.BUY):
    return MarketEvent("new", "X", identifier, side, price=10, quantity=quantity, owner=88)


def test_dust_rejection_opens_the_symbol_and_never_cancels_a_valid_order(engine):
    assert engine.apply(new(1, 1e-13), 1).outcome.reason == "INVALID_ORDER"
    assert engine.snapshot().books == (BookSnapshot("X"),)
    valid = engine.apply(new(1, 2), 2)
    assert valid.resting_order_count == 1
    invalid = engine.apply(MarketEvent("replace", "X", 1, quantity=1e-13), 3)
    assert (
        invalid.outcome.reason == "INVALID_REPLACEMENT" and invalid.state_hash == valid.state_hash
    )


def test_missing_order_types_cannot_count_as_native_rejections(engine):
    event = MarketEvent("new", "X", 1, OrderSide.BUY, quantity=1, order_type=OrderType.MARKET)
    with pytest.raises(ValueError, match="only FIFO limit"):
        engine.apply(event, 1)
    assert engine.snapshot().books == ()
