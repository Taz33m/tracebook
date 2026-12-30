"""C++ rendering must work in an ordinary Tracebook install without a compiler."""

from decimal import Decimal, localcontext
import runpy

import pytest

from tracebook.conformance import ConformanceConfig
from tracebook.scaffold.cpp import render


def test_cpp_render_is_deterministic_and_keeps_build_deps_optional():
    files = render()
    assert files == render()
    assert files["requirements.txt"] == b"pybind11==3.0.1\n"
    assert files[".gitignore"].startswith(b"/_tracebook_cpp*.so")
    assert not any(name.endswith((".so", ".in")) for name in files)
    for path, contents in files.items():
        if path.endswith(".py"):
            compile(contents, path, "exec")


@pytest.fixture
def units(tmp_path):
    path = tmp_path / "units.py"
    path.write_bytes(render()["units.py"])
    return runpy.run_path(str(path))["Units"]


def test_native_grid_rounds_only_tick_inputs(units):
    grid = units(ConformanceConfig(quantity_decimal_places=0), 12)
    assert grid.ticks(1.015) == 101
    assert grid.ticks(100.004) == 10000
    assert grid.ticks(0.005) == 0
    assert grid.ticks(-1) == 0
    assert grid.lots(0) == 0
    assert grid.lots(1e-12) == 1
    assert grid.lots(4.125) == 4_125_000_000_000
    assert units(ConformanceConfig(), 0).lots(2**64 - 1) == 2**64 - 1
    with pytest.raises(RuntimeError, match="off the native lot grid"):
        grid.lots(1e-13)
    with pytest.raises(RuntimeError, match="64-bit"):
        grid.lots(2e7)
    with pytest.raises(RuntimeError, match="64-bit"):
        grid.ticks(2**64)
    with pytest.raises(RuntimeError, match="64-bit"):
        grid.ticks(1e307)


def test_exact_native_prices_and_lots_even_with_low_ambient_precision(units):
    grid = units(ConformanceConfig(tick_size=0.000000000000000001), 18)
    with localcontext() as context:
        context.prec = 3
        assert grid.price(2**64 - 1) == Decimal("18.446744073709551615")
        assert grid.quantity(2**64 - 1) == Decimal("18.446744073709551615")
        assert grid.lots(1.125) == 1_125_000_000_000_000_000


def test_bindings_fail_on_unsupported_settings(units):
    with pytest.raises(RuntimeError, match="FIFO"):
        units(ConformanceConfig(matching_algorithm="pro_rata"), 12)
    with pytest.raises(RuntimeError, match="self_trade_policy"):
        units(ConformanceConfig.from_dict({"self_trade_policy": "CANCEL_RESTING"}), 12)
    with pytest.raises(RuntimeError, match="lot_places"):
        units(ConformanceConfig(), 19)
