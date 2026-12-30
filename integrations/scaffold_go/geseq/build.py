"""Build a disposable candidate from a local module cache. Never change the checkout."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess  # nosec B404

from tracebook.conformance import ExternalProcessAdapterFactory
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.go import render
from tracebook.scaffold.project import publish

HERE = Path(__file__).resolve().parent
REVISION = "088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7"
MODULE = "github.com/geseq/orderbook"
VERSION = "v0.0.0-20260725040736-088c6cfe3e28"


def _go(root: Path, *args: str) -> str:
    result = subprocess.run(  # nosec B603 B607
        ["go", *args],
        cwd=root,
        env={**os.environ, "GOPROXY": "off", "GOWORK": "off", "GOTOOLCHAIN": "local"},
        stdout=subprocess.PIPE,
        text=True,
        check=False,
        timeout=120,
    )
    if result.returncode:
        raise ValueError(f"go {args[0]} failed in {root}\n{result.stdout}")
    return result.stdout.strip()


@dataclass(frozen=True)
class Candidate:
    project: Path
    version: str
    lines: dict[str, int]

    @property
    def factory(self) -> ExternalProcessAdapterFactory:
        return ExternalProcessAdapterFactory([str(self.project / "adapter")])


def _pins() -> dict[str, bytes]:
    return {name: (HERE / name).read_bytes() for name in ("go.mod", "go.sum")}


def starter_sources() -> dict[str, bytes]:
    files = render()
    files.update(_pins())
    for name in ("engine.go", "native_test.go", "priority_test.go"):
        files[name] = (HERE / name).read_bytes()
    files.update(fixtures(extended=True))
    return files


def source_lines(files: dict[str, bytes]) -> dict[str, int]:
    """Physical Go lines including blanks and comments, excluding module manifests."""
    counts = dict(translation=0, generated_runtime=0, trial_tests=0, generated_tests=0)
    generated = render()
    for name, data in files.items():
        if not name.endswith(".go"):
            continue
        if name.endswith("_test.go"):
            label = "generated_tests" if name in generated else "trial_tests"
        else:
            label = (
                "generated_runtime" if name in generated and name != "engine.go" else "translation"
            )
        counts[label] += len(data.splitlines())
    return counts


def starter(destination: Path) -> Candidate:
    files = starter_sources()
    root = publish(destination, files)
    _go(root, "mod", "verify")
    _go(root, "test", "-mod=readonly", "-count=1", ".")
    _go(root, "build", "-mod=readonly", "-o", "adapter", ".")
    return Candidate(root, VERSION, source_lines(files))
