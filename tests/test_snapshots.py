from decimal import Decimal, localcontext

import pytest

from tracebook.snapshots.numbers import display, units


def test_price_and_quantity_survive_aggregation_even_in_low_precision_clients():
    with localcontext() as ctx:
        ctx.prec = 2
        large = units(Decimal("123456789012345678901234567890.10"), "p")
        tiny = units("1.00e-64", "q")
        assert display(large + tiny) == "123456789012345678901234567890.1" + "0" * 62 + "1"
        assert units(display(large + tiny), "q") == large + tiny
        assert display(units("0.1", "q") + units("2e-1", "q")) == "0.3"
        assert display(large - large) == "0"
        assert display(-units(10, "p")) == "-10"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        0,
        -1,
        0.1,
        " 1",
        "1_000",
        "NaN",
        Decimal("Infinity"),
        "9e99999999",
        "1e-65",
        "1." + "0" * 64 + "1",
        "1e64",
    ],
)
def test_no_rounding_or_unbounded_expansion(bad):
    with pytest.raises(ValueError, match="bid price"):
        units(bad, "bid price")
