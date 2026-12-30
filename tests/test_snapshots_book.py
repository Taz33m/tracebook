import pytest

from tracebook.snapshots.model import collect, row
from tracebook.snapshots.numbers import UNIT


def test_preserve_priority_at_each_price_and_scope_identity_to_symbol():
    snap = collect(
        [
            row("X", "BUY", 1, "3", "a", order_id="002"),
            row("Y", "Sell", 1, "4", "b", order_id=1),
            row("X", "bid", "1.0", 2, "c", order_id=1),
        ]
    )
    assert [r.order_id for r in snap.levels["X", "bid", UNIT]] == ["002", "1"]
    assert len(snap.levels) == 2


def test_never_drop_order_identity_or_accept_conflicting_orders():
    first = row("X", "ASK", 1, 1, "1", order_id=42)
    with pytest.raises(ValueError, match="duplicate order_id"):
        collect([first, row("X", "bid", 2, 2, "2", order_id="42")])
    with pytest.raises(ValueError, match="every order"):
        collect([first, row("X", "ask", 1, 1, "2")])


@pytest.mark.parametrize("bad", [True, None, {}, "", " 123", "\u001b[0m"])
def test_opaque_ids_must_be_usable(bad):
    with pytest.raises(ValueError, match="row_1.order_id"):
        row("X", "bid", 2, 1, "row_1", order_id=bad)
