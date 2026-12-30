"""Build a standalone Rust adapter from the same protocol crate as FIFO proof."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path

from tracebook.conformance.model import ConformanceError

_CRATE = ("Cargo.toml", "src/lib.rs", "src/quantity.rs", "src/server.rs", "src/identity.rs")


def _sources() -> tuple[Path, Path]:
    # Source imports can coexist with a different installed release. Keep the
    # templates and wire contract from the same tree in that case.
    src = Path(__file__).resolve().parents[3]
    if src.name == "src" and (src.parent / "pyproject.toml").is_file():
        return src.parent / "integrations/rust_protocol", src.parent / "LICENSE"

    # Wheel data-files may live outside site-packages, including in a venv.
    try:
        files = metadata.files("tracebook-conformance") or ()
    except metadata.PackageNotFoundError:
        files = ()
    crate = license_file = None
    for entry in files:
        if entry.match("share/tracebook/fifo-proof/rust_protocol/Cargo.toml"):
            crate = Path(entry.locate()).parent
        if entry.match("*.dist-info/licenses/LICENSE"):
            license_file = Path(entry.locate())
    if crate is None or license_file is None:
        raise ConformanceError("installed distribution is missing Rust protocol sources or license")
    return crate, license_file


def _protocol() -> dict[str, bytes]:
    root, license_file = _sources()
    try:
        files = {f"rust_protocol/{name}": (root / name).read_bytes() for name in _CRATE}
        files["LICENSE"] = license_file.read_bytes()
    except OSError as exc:
        raise ConformanceError(f"could not read Rust protocol files: {exc}") from exc
    return files


_PROJECT = (
    "README.md",
    "Cargo.toml",
    "Cargo.lock",
    "src/main.rs",
    "src/lib.rs",
    "src/units.rs",
    "src/input.rs",
    "src/output.rs",
    "src/engine.rs",
    "src/lifecycle.rs",
    "tests/native.rs",
    "src/snapshot.rs",
)


def render() -> dict[str, bytes]:
    """Return the complete Rust project without running Cargo or inspecting a destination."""
    files = _protocol()
    project = Path(__file__).parent / "project"
    try:
        files.update((name, (project / name).read_bytes()) for name in _PROJECT)
    except OSError as exc:
        raise ConformanceError(f"could not read Rust scaffold: {exc}") from exc
    files[".gitignore"] = b"/target/\n"
    return files
