#!/usr/bin/env python3
"""Rebuild the benchmark engines and score every published submission again.

Needs Git, Go and network access for the engine and its modules.
"""

from __future__ import annotations

import argparse
import csv
import re
import shlex
import shutil
import subprocess  # nosec B404
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = "https://github.com/geseq/orderbook.git"
REVISION = "088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7"
CASES = ("real-fok", "real-stop", "ioc-sell", "amend-total", "amend-middle", "fok-price")
CAMPAIGN = "--profile fifo-full-v1 --seed 42 --traces 20 --events-per-trace 300".split()


def call(*command: str, cwd: Path) -> str:
    done = subprocess.run(  # nosec B603
        command, cwd=cwd, capture_output=True, text=True, check=False
    )
    if done.returncode:
        raise SystemExit(f"{' '.join(command)} failed\n{done.stderr[-2000:]}")
    return done.stdout


def build_engines(source: str, root: Path) -> dict[str, Path]:
    """One copy of the engine per case, plus the corrected engine and one with every fix."""
    base = root / "base"
    if Path(source).exists():
        source = str(Path(source).resolve())
    call("git", "clone", "--quiet", source, str(base), cwd=root)
    call("git", "checkout", "--quiet", REVISION, cwd=base)
    engines = {}
    variants = {"clean": [], "all-fixed": ["other-defects"], **{case: [case] for case in CASES}}
    for name, patches in variants.items():
        engines[name] = root / name
        shutil.copytree(base, engines[name])
        for patch in ("corrected", *patches):
            call("git", "apply", str(HERE / "patches" / f"{patch}.patch"), cwd=engines[name])
    return engines


def go_test(engine: Path, submission: Path, test: str, repeat: int = 1) -> str:
    """Run one submitted test alone beside the engine's own test files."""
    target = engine / "submission_test.go"
    shutil.copyfile(submission, target)
    command = ["go", "test", f"-count={repeat}", "-timeout=60s", "-run", f"^{test}$", "-v", "."]
    try:
        done = subprocess.run(  # nosec B603
            command, cwd=engine, capture_output=True, text=True, check=False
        )
    finally:
        target.unlink()
    return done.stdout + done.stderr


def verdict(engine: Path, submission: Path, test: str) -> str:
    log = go_test(engine, submission, test, repeat=3)
    if "panic:" in log:
        return "panic"
    for word, result in (("PASS", "pass"), ("FAIL", "fail")):
        if log.count(f"--- {word}: {test} ") == 3:
            return result
    return "invalid"


def count_commands(engine: Path, submission: Path) -> int:
    """Count the orders, cancels and amendments a test sends to the corrected engine."""
    source = engine / "orderbook.go"
    original = source.read_text(encoding="utf-8")
    entry = r"(func \(ob \*OrderBook\) (?:AddOrder|CancelOrder|AmendOrder)\([^\n]*\{\n)"
    marked, found = re.subn(entry, r'\1println("ENGINE-COMMAND")' + "\n", original)
    if found != 3:
        raise SystemExit("the engine's entry points moved")
    source.write_text(marked, encoding="utf-8")
    try:
        return go_test(engine, submission, "TestRegression").count("ENGINE-COMMAND")
    finally:
        source.write_text(original, encoding="utf-8")


def score(row: dict[str, str], engines: dict[str, Path]) -> dict[str, str]:
    given, clean = engines[row["case"]], engines["clean"]
    if row["part"] == "1":
        submission = HERE / "submissions" / f"{row['run']}.go.txt"
        pair = [verdict(engine, submission, "TestRegression") for engine in (given, clean)]
        commands = count_commands(clean, submission)
        return {
            "found": "yes" if pair == ["fail", "pass"] else "no",
            "other_defects": "0",
            "false_alarms": "0",
            "engine_commands": str(commands),
        }
    hits = others = false_alarms = 0
    for submission in sorted((HERE / "submissions").glob(f"{row['run']}-*.go.txt")):
        test = f"TestFinding{submission.name.split('-')[1][0]}"
        pair = [verdict(engine, submission, test) for engine in (given, clean)]
        if pair == ["fail", "pass"]:
            hits += 1
        elif "pass" not in pair and verdict(engines["all-fixed"], submission, test) == "pass":
            others += 1
        else:
            # Includes a test that passes on the given engine or does not build.
            false_alarms += 1
    return {
        "found": "yes" if hits else "no",
        "other_defects": str(others),
        "false_alarms": str(false_alarms),
        "engine_commands": "",
    }


def build_adapter(engine: Path, root: Path) -> Path:
    from tracebook.scaffold.go import render

    project = root / f"adapter-{engine.name}"
    for name, content in render().items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    shutil.copyfile(HERE / "adapter.go.txt", project / "engine.go")
    for name in ("go.mod", "go.sum"):
        shutil.copyfile(HERE.parent / "scaffold_go/geseq" / name, project / name)
    call("go", "mod", "edit", f"-replace=github.com/geseq/orderbook={engine}", cwd=project)
    call("go", "mod", "tidy", cwd=project)
    call("go", "build", "-o", "adapter", ".", cwd=project)
    return project / "adapter"


def campaigns(engines: dict[str, Path], root: Path) -> int:
    """Run the standard campaign on each engine, with no agent."""
    changed = 0
    with (HERE / "campaigns.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        adapter = build_adapter(engines[row["case"]], root)
        command = ["tracebook", "campaign", *CAMPAIGN]
        command += ["--output-dir", str(root / f"campaign-{row['case']}")]
        command += ["--candidate-cmd", shlex.quote(str(adapter))]
        done = subprocess.run(  # nosec B603
            command, cwd=root, capture_output=True, text=True, check=False
        )
        if done.returncode not in (0, 1):
            raise SystemExit(done.stderr[-2000:])
        detected = "yes" if done.returncode else "no"
        changed += detected != row["detected"]
        print(f"campaign  {row['case']:<13} detected {detected}")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--engine", default=ENGINE, help="Git URL or local clone of the engine")
    parser.add_argument(
        "--campaigns", action="store_true", help="also run Tracebook on each engine"
    )
    args = parser.parse_args()
    with (HERE / "runs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    changed = 0
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch).resolve()
        engines = build_engines(args.engine, root)
        for row in rows:
            fresh = score(row, engines)
            same = all(row[key] == value for key, value in fresh.items())
            changed += not same
            detail = " ".join(f"{key}={value}" for key, value in fresh.items() if value)
            note = "" if same else "  CHANGED"
            print(f"{row['run']}  {row['case']:<13}{row['arm']:<10}{detail}{note}")
        if args.campaigns:
            changed += campaigns(engines, root)
    print("Every result matches." if not changed else f"{changed} results changed.")
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
