"""Render a test from bounded quantities and validate each pinned red/green pair."""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404
import tempfile
from importlib import metadata
from pathlib import Path

from ..recording import demo
from .case import PINS, digest, encode

_MODULE = "github.com/intrepidkarthi/orderbook"
_FILES = ("go.mod", "go.sum", "head.mod", "head.sum", "status_test.go")
_BEFORE = "\t\tdelete(e.icebergOrders, ib.Order.ID)\n\t}\n\tdst = e.cascadeStops(dst)"
_AFTER = _BEFORE.replace(
    "\n\t}", "\n\t} else if status == types.OrderStatusFilled {\n\t\tstatus = ib.Order.Status\n\t}"
)
_CASES = ("no_cross", "first_peak", "two_peaks", "partial_reload", "full_cross", "agent_refill")


def _source() -> Path:
    try:
        installed = metadata.files("tracebook-conformance")
    except metadata.PackageNotFoundError:
        installed = None
    for entry in installed or ():
        if entry.match("share/tracebook/agent/iceberg/status_test.go"):
            return Path(entry.locate()).parent
    return Path(__file__).resolve().parents[3] / "integrations/scaffold_go/iceberg"


def recipe() -> str:
    root = _source()
    pieces = {key: digest((root / key).read_bytes()) for key in _FILES}
    return digest(encode(dict(files=pieces, before=_BEFORE, after=_AFTER)))


def render(offered: int) -> bytes:
    if type(offered) is not int or not 4 <= offered <= 64:
        raise ValueError("invalid native test size")
    test = (_source() / "status_test.go").read_text(encoding="utf-8")
    marker = '\t\t{"full_cross", 2, 2, 1},'
    if test.count(marker) != 1:
        raise ValueError("unexpected Go template")
    test = test.replace(marker, marker + f'\n\t\t{{"agent_refill", {offered}, {offered+1}, 1}},')
    return test.encode()


def _go(root: Path, *args: str, code: int = 0) -> str:
    # Use fixed commands, an isolated working tree and no user Go flags or workspaces.
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "TMPDIR", "GOCACHE", "GOMODCACHE")
        if k in os.environ
    }
    env.update(GOWORK="off", GOENV="off", GOTOOLCHAIN="local", CGO_ENABLED="0")
    try:
        result = subprocess.run(  # nosec B603 B607
            ["go", *args],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=150,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("native check requires Go 1.24+ and available pinned modules") from exc
    if result.returncode != code:
        detail = (result.stderr or result.stdout)[-500:]
        raise ValueError(f"unexpected go {args[0]} exit {result.returncode}: {detail}")
    return result.stdout


def _check(log: str, control: bool, data: bytes, offered: int) -> dict:
    """An arbitrary compiler error or unrelated assertion cannot count as a reproduction."""
    rows = data.splitlines(keepends=True)
    name = "control" if control else "affected"
    example = json.loads(demo._read(name).splitlines()[1])
    example.update(session="agent_refill", filled=offered, total=offered + 1)
    if len(rows) != 6 or b"".join(rows[:5]) != demo._read(name) or json.loads(rows[-1]) != example:
        raise ValueError("native observations changed")
    results = {}
    errors = {}
    for line in log.splitlines():
        event = json.loads(line)
        test = event.get("Test", "")
        if not test.startswith("TestIcebergResult/"):
            continue
        key = test.split("/", 1)[1]
        if event["Action"] in ("pass", "fail", "skip"):
            results[key] = event["Action"]
        if "reported FILLED, want " in event.get("Output", ""):
            errors[key] = event["Output"].strip().split("want ")[-1]
        if "status_test.go:" in event.get("Output", "") and not any(
            text in event["Output"] for text in ("reported=", "reported FILLED, want ")
        ):
            raise ValueError("unexpected native failure")
    failures = (
        {}
        if control
        else dict(
            first_peak="NEW", two_peaks="NEW", partial_reload="PARTIALLY_FILLED", agent_refill="NEW"
        )
    )
    if results != {k: "fail" if k in failures else "pass" for k in _CASES} or errors != failures:
        raise ValueError("expected exact native subtest outcomes and status failures")
    return {
        "subtests": results,
        "observations_sha256": digest(data),
        "expected_order_status": errors,
    }


def run(test: bytes, offered: int) -> list[dict]:
    root = _source()
    runs = []
    for stem, pin in zip(("go", "head"), PINS):
        with tempfile.TemporaryDirectory(prefix="tracebook-iceberg-") as tmp:
            work = Path(tmp)
            for suffix in (".mod", ".sum"):
                shutil.copyfile(root / (stem + suffix), work / ("go" + suffix))
            (work / "status_test.go").write_bytes(test)
            _go(work, "mod", "download")
            _go(work, "mod", "verify")
            info = json.loads(_go(work, "list", "-mod=readonly", "-m", "-json", _MODULE))
            version = info["Version"]
            if not (
                f"{_MODULE} {version} {info['Sum']}"
                in (root / (stem + ".sum")).read_text().splitlines()
            ):
                raise ValueError("Go module checksum mismatch")
            original = Path(info["Dir"])
            record = dict(revision=pin, module=version, module_sum=info["Sum"])
            for control in (False, True):
                name = "control" if control else "affected"
                source = original
                if control:
                    source = work / "local"
                    shutil.copytree(original, source)
                    engine = source / "pkg/matching/engine.go"
                    content = engine.read_text(encoding="utf-8")
                    if content.count(_BEFORE) != 1:
                        raise ValueError("local control does not apply")
                    engine.chmod(0o600)
                    engine.write_text(content.replace(_BEFORE, _AFTER), encoding="utf-8")
                    _go(work, "mod", "edit", "-replace=" + _MODULE + "=./local")
                # Use the same assertions on both builds. The fixture's -expect-stale
                # flag would accept FILLED and hide the original regression.
                log = _go(
                    work,
                    "test",
                    "-mod=readonly",
                    "-count=1",
                    "-json",
                    ".",
                    "-args",
                    "-observations=" + name,
                    code=0 if control else 1,
                )
                checked = _check(log, control, (work / name).read_bytes(), offered)
                record[name] = dict(
                    checked, engine_sha256=digest((source / "pkg/matching/engine.go").read_bytes())
                )
            runs.append(record)
    return runs
