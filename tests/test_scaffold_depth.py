"""Keep depth workloads bounded, orthogonal and independent of the doctor suite."""

import pytest

from tracebook.scaffold.checks import cases
from tracebook.scaffold.depth._cases import MAXIMUM, plan


def test_depth_prices_improve_both_sides_and_hold_single_price_queues_constant():
    runs = plan(3, 4)
    assert [run.name for run in runs] == [
        "bids-levels",
        "asks-levels",
        "bids-orders",
        "asks-orders",
    ]
    assert [[e.price for e in run.events()] for run in runs] == [
        [100, 100.25, 100.5],
        [100, 99.75, 99.5],
        [100] * 4,
        [100] * 4,
    ]
    for run, longer in zip(runs, plan(MAXIMUM, MAXIMUM)):
        assert longer.events()[: run.limit] == run.events()
        assert min(e.price for e in longer.events()) > 0
        assert all(e.side == run.side and e.quantity == 1 for e in run.events())
        assert len({e.order_id for e in longer.events()}) == MAXIMUM
        assert run.events()[0].order_id > run.events()[1].order_id
    assert (len(cases()), len(cases(extended=True))) == (11, 21)


@pytest.mark.parametrize("bad", [-1, 0, MAXIMUM + 1, True, 1.0, "12", None])
def test_depth_limits_are_strict(bad):
    with pytest.raises(ValueError, match="levels"):
        plan(bad, 1)
    with pytest.raises(ValueError, match="orders"):
        plan(1, bad)
