"""Exercise the Java starter's build boundary independently of JPype."""

import importlib.util
import subprocess
import sys

import pytest

from tracebook.scaffold.java import render


def project(root):
    root.mkdir(exist_ok=True)
    for name, data in render().items():
        (root / name).write_bytes(data)
    spec = importlib.util.spec_from_file_location("local_project", root / "_project.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(root, *args, check=True):
    return subprocess.run(
        [sys.executable, "-B", "build.py", *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=90,
        check=check,
    )


def test_invalid_pin_clears_even_an_existing_archive_before_any_compiler_runs(tmp_path):
    adapter = project(tmp_path)
    adapter.JAR.write_bytes(b"older build")
    result = build(
        tmp_path, "--pin-sources", tmp_path, "example.Book", "invalid", "invalid", check=False
    )
    assert result.returncode == 2 and "full lowercase Git revision" in result.stderr
    assert not adapter.JAR.exists()
    with pytest.raises(RuntimeError, match="missing adapter.jar"):
        adapter.read_build()
