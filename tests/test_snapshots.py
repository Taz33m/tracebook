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


def test_native_unit_multiplication_never_rounds_or_uses_ambient_precision():
    from tracebook.snapshots.numbers import scaled_units

    with localcontext() as ctx:
        ctx.prec = 1
        assert display(scaled_units(10025, "px", units("0.01", "u"))) == "100.25"
        assert display(scaled_units(1750000, "open", units("1e-6", "u"))) == "1.75"
        assert display(scaled_units("0.1", "px", units("0.25", "u"))) == "0.025"
        assert display(scaled_units(10**63, "px", units("1e-64", "u"))) == "0.1"
    for amount, factor in [("1e63", "10"), ("1e-64", "0.1"), ("1.1e-63", "0.5")]:
        with pytest.raises(ValueError, match="level.price: converted"):
            scaled_units(amount, "level.price", units(factor, "u"))
