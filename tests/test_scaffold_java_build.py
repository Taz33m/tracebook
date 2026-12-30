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
    alias = tmp_path / "alternate"
    alias.symlink_to(tmp_path, target_is_directory=True)
    build(first.ROOT, "--sources", alias / left.name)
    assert json.loads(first.SOURCE_PATHS.read_text()) == [os.path.join("..", left.name)]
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


def source_pin(root):
    from tracebook.conformance.evidence import candidate_snapshot_id

    library = root / "library"
    library.mkdir()
    (library / "Market.java").write_text("package example; public class Market {}")
    engine = root / "Engine.java"
    source = engine.read_text().replace(
        "public Engine(String symbol) {", "public Engine(String symbol) { new example.Market();"
    )
    engine.write_text(source)
    return ["--pin-sources", library, "example.Market", "a" * 40, candidate_snapshot_id(library)]


@native
def test_verified_java_revision_must_match_clean_git_sources(tmp_path):
    from tracebook.conformance.evidence import candidate_snapshot_id

    adapter = project(tmp_path)
    args = source_pin(tmp_path)
    library = args[1]

    def git(*options):
        return subprocess.check_output(["git", *options], cwd=library, text=True).strip()

    git("init", "-q")
    git("add", "Market.java")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "source")
    revision = git("rev-parse", "HEAD")
    args[3] = revision
    build(tmp_path, *args)
    record = adapter.read_build()
    assert record["revision"] == revision and record["revision_provenance"] == "git"
    args[3] = "0" * len(revision)
    failed = build(tmp_path, *args, check=False)
    assert failed.returncode == 2 and "checkout HEAD" in failed.stderr
    assert not adapter.JAR.exists()
    (library / "Extra.java").touch()
    args[3:] = [revision, candidate_snapshot_id(library)]
    dirty = build(tmp_path, *args, check=False)
    assert dirty.returncode == 2 and "must be clean" in dirty.stderr
    assert not adapter.JAR.exists()


@native
def test_offline_source_pin_requires_explicit_revision_declaration(tmp_path):
    adapter = project(tmp_path)
    args = source_pin(tmp_path)
    built = build(tmp_path, *args)
    assert "Omitting unverified revision" in built.stderr
    record = adapter.read_build()
    assert "revision" not in record and record["revision_provenance"] == "snapshot_only"
    assert record["snapshot_id"] == args[4]
    declared = build(tmp_path, "--declared-revision", *args)
    assert "caller-declared revision" in declared.stderr
    record = adapter.read_build()
    assert record["revision"] == args[3] and record["revision_provenance"] == "declared"


def test_java_guide_documents_dependency_retention_and_declared_exports():
    output = render()
    assert b"/.tracebook-sources.json" in output[".gitignore"]
    guide = output["README.md"].decode()
    assert ".tracebook-sources.json" in guide and "--declared-revision" in guide
    assert "nonpositive ticks or lots" in guide
    assert "nonpositive reduction quantities" in guide
