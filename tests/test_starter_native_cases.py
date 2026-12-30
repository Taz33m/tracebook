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


def test_source_ids_beyond_binary64_survive_replacement_and_multi_maker_fills(engine):
    large = 2**64 - 1
    engine.apply(new(large, 2), 1)
    engine.apply(new(large - 1, 2), 2)
    engine.apply(MarketEvent("replace", "X", large, quantity=3), 3)
    sweep = engine.apply(new(large - 2, 4, OrderSide.SELL), 4)
    assert [(t.buy_order_id, t.sell_order_id) for t in sweep.trades] == [
        (large - 1, large - 2),
        (large, large - 2),
    ]
    (left,) = engine.snapshot().books[0].bids
    assert (left.order_id, left.owner, left.remaining_quantity) == (large, 88, "1")
    assert list(engine.native["X"]) == [large] and len(engine.sources["X"]) == 1
    engine.apply(MarketEvent("reduce", "X", large, quantity=1), 5)
    assert engine.native["X"] == engine.sources["X"] == {}
    engine.apply(new(large, 2), 6)
    engine.apply(MarketEvent("cancel", "X", large), 7)
    assert engine.native["X"] == engine.sources["X"] == {}
    engine.apply(new(large, 2), 8)
    engine.apply(MarketEvent("clear", "X"), 9)
    assert engine.native["X"] == engine.sources["X"] == {}
