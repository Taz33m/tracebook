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


@pytest.fixture
def headers(tmp_path):
    from tracebook.conformance.evidence import candidate_snapshot_id

    path = tmp_path / "_headers.py"
    path.write_bytes(render()["_headers.py"])
    root = tmp_path / "native headers"
    root.mkdir()
    (root / "market.hpp").write_bytes(b"original")
    cls = runpy.run_path(str(path))["Headers"]
    return cls, (root, "market.hpp", "a" * 40, candidate_snapshot_id(root))


def test_header_pin_must_match_a_real_input_and_current_contents(headers, tmp_path):
    cls, args = headers
    source = cls(*args)
    for revision in ("short", "UPPER", "x" * 40):
        with pytest.raises(ValueError, match="Git revision"):
            cls(args[0], args[1], revision, args[3])
    with pytest.raises(ValueError, match="inside"):
        cls(args[0], "../_headers.py", *args[2:])
    source.header.write_bytes(b"modified")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        cls(*args)
    with pytest.raises(ValueError, match="snapshot mismatch"):
        source.check_build(tmp_path / "missing")


def test_pinned_header_must_reach_the_compiler_dependencies(headers, tmp_path):
    cls, args = headers
    source = cls(*args)
    depfile = tmp_path / "compiler.d"
    escaped = str(source.header).replace(" ", "\\ ")
    depfile.write_text(f"bridge.o: main.cpp \\\n {escaped}\n")
    source.check_build(depfile)
    depfile.write_text(f"bridge.o: main.cpp {escaped}.old\n")
    with pytest.raises(ValueError, match="did not include"):
        source.check_build(depfile)


def test_include_alias_uses_the_compiler_path_but_must_resolve_inside(headers, tmp_path):
    from tracebook.conformance.evidence import candidate_snapshot_id

    cls, (root, name, revision, _) = headers
    link = root / "alias.hpp"
    link.symlink_to(name)
    source = cls(root, link.name, revision, candidate_snapshot_id(root))
    deps = tmp_path / "build.d"
    escaped = str(link).replace(" ", "\\ ")
    deps.write_text(f"adapter.o: helper.cpp {escaped}\n")
    source.check_build(deps)
    link.unlink()
    link.symlink_to(tmp_path / "_headers.py")
    with pytest.raises(ValueError, match="inside"):
        cls(root, link.name, revision, source.snapshot)


def test_mislabeled_liquibook_source_cannot_build_a_trial(tmp_path, monkeypatch):
    from integrations.scaffold_cpp import trial

    destination = tmp_path / "stage"
    monkeypatch.setattr(trial.shutil, "which", lambda command: command)
    monkeypatch.setattr(trial.subprocess, "check_output", lambda *args, **kwargs: "wrong")
    with pytest.raises(ValueError, match="revision"):
        trial.compile_trial(tmp_path, destination)
    monkeypatch.setattr(trial.subprocess, "check_output", lambda *args, **kwargs: trial.REVISION)
    (tmp_path / "src").mkdir()
    (tmp_path / "src/order_book.h").write_bytes(b"stale")
    with pytest.raises(ValueError, match="snapshot"):
        trial.compile_trial(tmp_path, destination)
    assert not destination.exists()


def test_cpp_guide_references_the_actual_hook_names_and_local_commands():
    files = render()
    readme = files["README.md"].decode()
    for hook in ("submit", "cancel", "reduce", "replace", "clear", "snapshot"):
        assert f"`{hook}`" in readme
        assert f" {hook}(".encode() in files["engine.hpp"]
    assert "python test_engine.py Hooks.test_cancel" in readme
    assert "tracebook doctor . --candidate python adapter.py" in readme


@pytest.mark.parametrize(
    ("category", "code", "label"), [("protocol", 2, "ERROR"), ("book_state", 1, "DIFFERENT")]
)
def test_cpp_trial_preserves_operational_errors_and_points_to_replay(
    tmp_path, capsys, category, code, label
):
    from integrations.scaffold_cpp import trial

    campaign = {
        "traces": [{"divergence": {"category": category}}],
        "failure": {
            "failure_class": category,
            "original_divergence_event": 7,
            "minimized_event_count": 3,
        },
    }
    payload = {
        "artifact_type": "tracebook.conformance.qualification",
        "campaign": campaign,
        "qualified": False,
    }
    assert trial.summarize(payload, tmp_path / "qualification.json") == code
    output = capsys.readouterr().out
    assert output.startswith(label)
    assert "event 7" in output and "3 events" in output
    assert str(tmp_path / "reduced.jsonl") in output
