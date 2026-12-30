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
        env={
            **os.environ,
            "GOPROXY": "off",
            "GONOPROXY": "none",
            "GOWORK": "off",
            "GOTOOLCHAIN": "local",
        },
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
            label = "generated_tests" if generated.get(name) == data else "trial_tests"
        else:
            label = "generated_runtime" if generated.get(name) == data else "translation"
        counts[label] += len(data.splitlines())
    return counts


def starter(destination: Path) -> Candidate:
    files = starter_sources()
    root = publish(destination, files)
    _go(root, "mod", "verify")
    _go(root, "test", "-mod=readonly", "-count=1", ".")
    _go(root, "build", "-mod=readonly", "-o", "adapter", ".")
    return Candidate(root, VERSION, source_lines(files))


DRAFT = "c548804a7b3836fc56ce7e892961c927e04ad60c"
DRAFT_MODULE = "github.com/Taz33m/orderbook@v0.0.0-20260719230743-c548804a7b38"
DRAFT_SUM = "h1:M8xxqf/vN092G5j9xu+ymUCEv0w7mHdxwyfjz6YximY="
DRAFT_FILES = {
    "main.go": "264ea159f7ffa31a32664fbdbac364cab357cc13d212d39ef194c6eaefb3f7dd",
    "main_test.go": "b57bff372317679ab3b9642e32a0ff476098e4c041aa02643d2f9f1f67963a41",
}


def compare_sources(merged: Path, draft: Path) -> int:
    """Verify source equivalence independently of the draft adapter's own identity."""

    def sources(root: Path) -> dict[str, bytes]:
        return {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in [root / "go.mod", root / "go.sum", *root.rglob("*.go")]
        }

    now = sources(merged)
    before = sources(draft)
    for name in DRAFT_FILES:
        before.pop(f"cmd/tracebook-adapter/{name}", None)
    if "orderbook.go" not in now or now != before:
        raise ValueError("historical and merged engine sources differ")
    return len(now)


def historical(destination: Path) -> Candidate:
    """Build the old unmodified main against the same dependency pins as the starter."""
    from hashlib import sha256
    import json

    root = publish(destination, {**_pins(), **fixtures(extended=True)})
    _go(root, "mod", "verify")
    current = Path(_go(root, "list", "-mod=readonly", "-m", "-f", "{{.Dir}}", MODULE))
    # go list can succeed with an empty Dir if only module metadata is cached.
    if not current.is_absolute() or not current.is_dir():
        raise ValueError("missing geseq source directory in the Go module cache")
    info = json.loads(_go(root, "mod", "download", "-json", DRAFT_MODULE))
    if info["Sum"] != DRAFT_SUM:
        raise ValueError("unexpected draft module checksum")
    draft = Path(info.get("Dir", ""))
    if not draft.is_absolute() or not draft.is_dir():
        raise ValueError("missing archived source directory in the Go module cache")
    compare_sources(current, draft)

    files = {}
    for name, digest in DRAFT_FILES.items():
        data = (draft / "cmd" / "tracebook-adapter" / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected draft adapter bytes for {name}")
        files[name] = data
    # The original tests use additional dependencies. Count them separately.
    (root / "main.go").write_bytes(files["main.go"])
    _go(
        root,
        "build",
        "-mod=readonly",
        "-ldflags",
        f"-X main.engineVersion={DRAFT}",
        "-o",
        "adapter",
        ".",
    )
    return Candidate(root, DRAFT, source_lines(files))
