import pytest

from tracebook.conformance.model import ConformanceConfig, BookSnapshot, Outcome, TradeFill
from tracebook.scaffold.checks import cases
from tracebook.scaffold.runtime import Binding, applied, rejected, Result


def test_translation_uses_native_results_and_live_state():
    class Native(Binding):
        def submit(self, event):
            return applied(TradeFill("TEST", 1, 2, "100", "1"))

        def cancel(self, event):
            return rejected("ORDER_NOT_ACTIVE", "not open")

        def books(self):
            return [BookSnapshot("Z"), BookSnapshot("TEST")]

    peer = Native(ConformanceConfig())
    submit, cancel = cases()[0].events[0], cases()[1].events[-1]
    observed = peer.apply(submit, 1)
    assert observed.state_hash == peer.snapshot().digest()
    assert observed.trades[0].buy_order_id == 1
    assert peer.apply(cancel, 2).outcome.reason == "ORDER_NOT_ACTIVE"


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
