"""Exercise the Java starter's build boundary independently of JPype."""

import importlib.util
import json
import os
import subprocess
import sys
from zipfile import ZipFile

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


def archive(adapter, manifest=None):
    with ZipFile(adapter.JAR, "w") as jar:
        jar.writestr(adapter.MANIFEST, manifest if manifest is not None else adapter.manifest())
        jar.writestr(
            adapter.RECORD, json.dumps({"inputs": adapter.inputs(), "classes": {}, "sources": []})
        )


def test_changed_jar_class_path_cannot_redirect_the_jvm(tmp_path):
    adapter = project(tmp_path)
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / ("with spaces " + "a" * 80 + ".jar")).write_bytes(b"library")
    archive(adapter)
    assert adapter.read_build()["inputs"] == adapter.inputs()
    assert b"%20" in adapter.manifest() and b"\r\n " in adapter.manifest()
    archive(adapter, b"Manifest-Version: 1.0\r\nClass-Path: ../other.jar\r\n\r\n")
    with pytest.raises(RuntimeError, match="invalid adapter.jar"):
        adapter.read_build()


def test_unsupported_zip_method_reports_invalid_artifact(tmp_path):
    adapter = project(tmp_path)
    archive(adapter)
    data = bytearray(adapter.JAR.read_bytes())
    for marker, offset in [(b"PK\x03\x04", 8), (b"PK\x01\x02", 10)]:
        data[data.index(marker) + offset] = 253
    adapter.JAR.write_bytes(data)
    with pytest.raises(RuntimeError, match="invalid adapter.jar, rerun python build.py"):
        adapter.read_build()


def test_zip_reader_failure_has_the_same_rebuild_hint(tmp_path, monkeypatch):
    adapter = project(tmp_path)
    archive(adapter)

    def unsupported(*args):
        raise NotImplementedError("unsupported compression")

    monkeypatch.setattr(ZipFile, "read", unsupported)
    with pytest.raises(RuntimeError, match="invalid adapter.jar, rerun python build.py"):
        adapter.read_build()


native = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_JAVA") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_JAVA=1 with JDK 17+",
)


@native
def test_dependency_locations_are_portable_and_source_edits_require_a_rebuild(tmp_path):
    first = project(tmp_path / "first")
    other = project(tmp_path / "unrelated path")
    left, right = tmp_path / "market", tmp_path / "another market"
    for root in (left, right):
        root.mkdir()
        (root / "Market.java").write_text("package sample; public class Market {}")
    build(first.ROOT, "--sources", left)
    build(other.ROOT, "--sources", right)
    assert first.JAR.read_bytes() == other.JAR.read_bytes()
    assert str(tmp_path) not in first.SOURCE_PATHS.read_text()
    assert first.read_build() == other.read_build()

    original = left / "Market.java"
    (left / "Added.java").touch()
    with pytest.raises(RuntimeError, match="inputs changed"):
        first.read_build()
    (left / "Added.java").unlink()
    original.write_text("package sample; public class Market { public int size; }")
    with pytest.raises(RuntimeError, match="inputs changed"):
        first.read_build()
    original.unlink()
    with pytest.raises(RuntimeError, match="inputs changed"):
        first.read_build()
    other.SOURCE_PATHS.unlink()
    with pytest.raises(RuntimeError, match="inputs changed"):
        other.read_build()
