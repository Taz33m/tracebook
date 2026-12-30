"""Build only the bytes a user receives, with module downloads disabled."""

import os
from pathlib import Path
import re
import shutil
import subprocess  # nosec B404

import pytest

from tracebook.conformance import AdapterProtocolError, ConformanceConfig, ExternalProcessAdapter
from tracebook.scaffold.go import render


def test_go_project_is_self_contained():
    project = render()
    assert {"go.mod", "engine.go", "engine_test.go", "main.go", "README.md"} <= set(project)
    assert all(Path(name).name == name for name in project)
    assert all(data.decode("utf-8").endswith("\n") for data in project.values())
    assert b"require" not in project["go.mod"]
    project.pop("engine.go")
    assert "engine.go" in render()


def _go(root: Path, *args: str, status: int = 0) -> str:
    command = shutil.which("go")
    if command is None:
        pytest.skip("Go is required to run the generated module")
    result = subprocess.run(  # nosec B603
        [command, *args],
        cwd=root,
        env={**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOPROXY": "off"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert result.returncode == status, result.stdout
    return result.stdout


def _project(root: Path, *, minimum: tuple[int, ...] = (1, 21)) -> None:
    version = _go(root, "version")
    match = re.search(r"go(\d+)\.(\d+)(?:\.(\d+))?", version)
    if match and tuple(int(p or "0") for p in match.groups()) < minimum:
        pytest.skip(f"Go {minimum} required, found {version.strip()}")
    for name, data in render().items():
        (root / name).write_bytes(data)


def test_go_module_builds_and_names_each_missing_hook(tmp_path):
    _project(tmp_path)
    _go(tmp_path, "vet", "./...")
    _go(tmp_path, "build", "-o", "adapter", ".")
    _go(tmp_path, "test", "-run", "^TestSupport", "./...")
    output = _go(tmp_path, "test", "./...", status=1)
    for name in ("Identity", "Open", "Submit", "Cancel", "Reduce", "Replace", "Clear", "Snapshot"):
        assert f"FAIL: TestEngineHooks/{name}" in output, output
    assert "engine.go: implement Submit" in output
    assert "FAIL: TestEngineLifecycle" in output
    with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*engine.go.*Name"):
        ExternalProcessAdapter([str(tmp_path / "adapter")], ConformanceConfig())


def test_go_callbacks_that_apply_without_mutation_fail_the_lifecycle(tmp_path):
    _project(tmp_path)
    (tmp_path / "engine.go").write_text(
        """package main

func bind(c Config) Hooks {
    noOp := func(Event) (Result,error) { return Applied(),nil }
    return Hooks{
        Identity: Identity{Name:"no-op", Version:"1", Language:"Go"},
        Open: func() error { return nil },
        Submit:noOp, Cancel:noOp, Reduce:noOp, Replace:noOp, Clear:noOp,
        Snapshot:func() ([]Book,error) { return nil,nil },
    }
}
""",
        encoding="utf-8",
    )
    output = _go(tmp_path, "test", "./...", status=1)
    assert "FAIL: TestEngineHooks" not in output
    assert "FAIL: TestEngineLifecycle" in output
    assert "event 1" in output and "want X with bids" in output
