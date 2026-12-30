from importlib import metadata
from pathlib import Path

import pytest

from tracebook.conformance.model import ConformanceError
from tracebook.scaffold import rust

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "integrations/rust_protocol"


def test_local_protocol_matches_shared_sources_even_with_a_wheel_installed(monkeypatch):
    def unexpected_lookup(_):
        pytest.fail("checkout must use local protocol")

    monkeypatch.setattr(metadata, "files", unexpected_lookup)
    paths = [CRATE / "Cargo.toml", *CRATE.glob("src/*.rs")]
    expected = {
        f"rust_protocol/{path.relative_to(CRATE).as_posix()}": path.read_bytes() for path in paths
    }
    assert rust._protocol() == {**expected, "LICENSE": (ROOT / "LICENSE").read_bytes()}


def test_installed_protocol_resolves_record_paths_without_copying_extra_files(
    tmp_path, monkeypatch
):
    site = tmp_path / "lib/python3/site-packages"
    monkeypatch.setattr(rust, "__file__", str(site / "tracebook/scaffold/rust/__init__.py"))
    data = tmp_path / "share/tracebook/fifo-proof/rust_protocol"
    (data / "src").mkdir(parents=True)
    for name in [*rust._CRATE, "src/extra.rs"]:
        (data / name).write_text(name, encoding="utf-8")
    license_file = site / "tracebook_conformance-0.1.dist-info/licenses/LICENSE"
    license_file.parent.mkdir(parents=True)
    license_file.write_bytes(b"license")
    entries = [
        metadata.PackagePath("../../../share/tracebook/fifo-proof/rust_protocol/Cargo.toml"),
        metadata.PackagePath(license_file.relative_to(site).as_posix()),
    ]
    for entry in entries:
        entry.dist = metadata.PathDistribution(license_file.parents[1])
    monkeypatch.setattr(metadata, "files", lambda _: entries)

    files = rust._protocol()
    assert files["LICENSE"] == b"license"
    assert files["rust_protocol/src/server.rs"] == b"src/server.rs"
    assert "rust_protocol/src/extra.rs" not in files
    (data / "src/lib.rs").unlink()
    with pytest.raises(ConformanceError, match="lib.rs"):
        rust._protocol()


def test_incomplete_wheel_does_not_emit_partial_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(rust, "__file__", str(tmp_path / "tracebook/scaffold/rust/__init__.py"))
    monkeypatch.setattr(metadata, "files", lambda _: None)
    with pytest.raises(ConformanceError, match="missing Rust protocol sources"):
        rust._protocol()


def test_render_locked_self_contained_project_without_cargo(monkeypatch):
    monkeypatch.setenv("PATH", "")
    files = rust.render()
    assert files == rust.render()
    assert all(isinstance(value, bytes) for value in files.values())
    assert all(not Path(path).is_absolute() and ".." not in Path(path).parts for path in files)
    assert b'path = "rust_protocol"' in files["Cargo.toml"]
    assert b'name = "tracebook-adapter"' in files["Cargo.lock"]
    assert b"target/" in files[".gitignore"]
    project = Path(rust.__file__).parent / "project"
    assert set(rust._PROJECT) == {
        path.relative_to(project).as_posix()
        for path in project.rglob("*")
        if path.is_file() and path.suffix in (".toml", ".lock", ".rs", ".md")
    }


def test_generated_guide_points_to_the_editable_surface():
    files = rust.render()
    readme = files["README.md"].decode()
    for path in ("src/engine.rs", "src/input.rs", "src/output.rs", "src/lifecycle.rs"):
        assert path in files and f"]({path})" in readme
    assert "cargo test --locked --test native" in readme
    assert "target/debug/tracebook-adapter" in readme
    for variable in ("TRACEBOOK_CANDIDATE_REVISION", "TRACEBOOK_CANDIDATE_SNAPSHOT"):
        assert variable in readme
        assert f'option_env!("{variable}")'.encode() in files["src/main.rs"]
