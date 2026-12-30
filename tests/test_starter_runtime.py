import pytest

from tracebook.conformance.model import (
    BookState,
    RestingOrder,
    ConformanceConfig,
    BookSnapshot,
    Outcome,
    TradeFill,
)
from tracebook.scaffold.checks import cases
from tracebook.scaffold.runtime import Binding, applied, rejected, Result


def test_translation_uses_native_results_and_live_state():
    class Native(Binding):
        pending = ()

        def submit(self, event):
            self.pending = (self.resting(event.order_id, event.owner, event.price, 3),)
            return applied(TradeFill("TEST", 1, 2, "100", "1"))

        def cancel(self, event):
            return rejected("ORDER_NOT_ACTIVE", "not open")

        def books(self):
            return [BookSnapshot("Z"), BookSnapshot("TEST", self.pending)]

    peer = Native(ConformanceConfig())
    submit, cancel = cases()[0].events[0], cases()[1].events[-1]
    assert peer.snapshot().order_count == 0
    observed = peer.apply(submit, 1)
    expected = BookState(
        (BookSnapshot("TEST", (RestingOrder(1, "100", "3", 1),)), BookSnapshot("Z"))
    )
    assert observed.state_hash == expected.digest()
    assert observed.resting_order_count == 1
    assert observed.trades == (TradeFill("TEST", 1, 2, "100", "1"),)
    assert peer.apply(cancel, 2).outcome.reason == "ORDER_NOT_ACTIVE"
    assert peer.snapshot() == expected


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        [],
        applied("unknown"),
        Result(Outcome("rejected", "INVALID_ORDER"), (TradeFill("TEST", 1, 2, "100", "1"),)),
    ],
)
def test_invalid_results_are_never_success(bad):
    class Native(Binding):
        def submit(self, event):
            return bad

    with pytest.raises((TypeError, ValueError), match="new"):
        Native(ConformanceConfig()).apply(cases()[0].events[0], 1)


def test_native_units_round_only_quantities_at_the_output_boundary():
    from decimal import Decimal

    engine = Binding(ConformanceConfig(quantity_decimal_places=2))
    order = engine.resting(5, 19, "1.123456789", Decimal("1.125"))
    trade = engine.fill("X", 5, 6, Decimal("1.123456789"), "1.135")
    assert order.price == trade.price == "1.123456789"
    assert order.remaining_quantity == "1.12" and trade.quantity == "1.14"
    with pytest.raises(ValueError):
        engine.fill("X", 1, 2, "1", "0.001")
