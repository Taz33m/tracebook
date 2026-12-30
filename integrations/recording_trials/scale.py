"""Compare record CLI output, elapsed time and peak RSS across two trusted source trees."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .sessions import SESSIONS
from .workloads import Workload, historical, nested

_ROOT = Path(__file__).resolve().parents[2]
_CASES = [s.ticker for s in SESSIONS] + ["nested"]
# Isolated mode excludes installed and working-directory packages. Both trees
# start with no bytecode cache and each sample has its own process high-water mark.
_RUN = """
import resource
import sys
sys.path.insert(0, sys.argv.pop(1))
from tracebook.conformance.cli import main
status = main(sys.argv[1:])
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
raise SystemExit(status)
"""


def _stage_tree(root: Path, dest: Path) -> Path:
    source = root.expanduser() / "src" / "tracebook"
    if not (source / "conformance" / "cli.py").is_file():
        raise ValueError(f"expected a Tracebook source tree at {root}")
    shutil.copytree(
        source, dest / "tracebook", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    return dest


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _launch(
    tree: Path,
    args: list[str],
    result: Path,
) -> tuple[dict, subprocess.CompletedProcess[bytes]]:
    # The operator supplies trusted local code trees. No shell or executable
    # lookup, and each child receives fixed CLI options and staged input paths.
    command = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        "-c",
        _RUN,
        str(tree),
        "record",
        *args,
        "--output",
        str(result),
    ]
    start = perf_counter()
    child = subprocess.run(command, capture_output=True, cwd=result.parent)  # nosec B603
    elapsed = perf_counter() - start
    if not child.stdout.rstrip(b"\n").isdigit():
        raise ValueError(f"{tree.name} record {args[0]} emitted unexpected stdout")
    peak = int(child.stdout) * (1 if sys.platform == "darwin" else 1024)
    return {"wall_seconds": round(elapsed, 6), "peak_rss_bytes": peak}, child


def _sample(tree: Path, args: list[str], result: Path) -> tuple[dict, str, bytes]:
    stats, child = _launch(tree, args, result)
    if child.returncode:
        raise ValueError(f"{tree.name} record {args[0]} failed with status {child.returncode}")
    digest = _digest(result)
    result.unlink()
    return stats, digest, child.stderr


def _late_controls(trees: dict[str, Path], data: Workload, reviewed: list[str]) -> list[str]:
    # Run these once per tree, separately from the successful samples. Leave
    # the measured inputs intact even if a control fails.
    with TemporaryDirectory(dir=data.source.parent) as directory:
        invalid = Path(directory) / "invalid.jsonl"
        with data.expected.open("rb") as source, invalid.open("xb") as handle:
            shutil.copyfileobj(source, handle)
            handle.write(b'{"op":"private"}\n')
        controls = {
            "invalid_expected_tail": (
                ["check", *reviewed, "--expected", str(invalid)],
                b"cannot load --expected as a normalized replay fixture",
            ),
            "stale_trace": (
                ["translate", *reviewed, "--expect-trace", "sha256:" + "0" * 64],
                b"trace differs from checked translation, review the capture and mapping",
            ),
        }
        target = Path(directory) / "result"
        for label, (args, message) in controls.items():
            for tree in trees.values():
                _, child = _launch(tree, args, target)
                if (
                    child.returncode != 2
                    or child.stderr != b"Conformance operation failed: " + message + b"\n"
                    or list(Path(directory).iterdir()) != [invalid]
                ):
                    raise ValueError(f"{tree.name} failed late error control {label}")
    return list(controls)


def measure(trees: dict[str, Path], data: Workload, repeats: int) -> dict:
    selector = json.loads(data.mapping.read_bytes())["operation_field"]
    source_args = [str(data.source), "--input-format", data.input_format]
    reviewed = [*source_args, "--mapping", str(data.mapping)]
    commands = {
        "inspect": ["inspect", *source_args, "--operation-field", selector],
        "check": ["check", *reviewed],
        "check_expected": ["check", *reviewed, "--expected", str(data.expected)],
        "translate_pinned": ["translate", *reviewed, "--expect-trace", data.trace_sha256],
    }
    results = {}
    for command, args in commands.items():
        reference = None
        samples: dict[str, list[dict]] = {name: [] for name in trees}
        for round_index in range(repeats):
            for name in reversed(trees) if round_index % 2 else trees:
                stats, digest, errors = _sample(trees[name], args, data.source.with_name("result"))
                if command == "translate_pinned" and digest != data.trace_sha256:
                    raise ValueError("published bytes differ from checked digest")
                if reference is not None and (digest, errors) != reference:
                    raise ValueError(f"{command} output or diagnostics differ between samples")
                reference = (digest, errors)
                samples[name].append(stats)
        if reference is None:
            raise ValueError("at least one sample is required")
        results[command] = {"output_sha256": reference[0], "samples": samples}
    return {
        "events": data.count,
        "trace_sha256": data.trace_sha256,
        "commands": results,
        "late_errors_verified": _late_controls(trees, data, reviewed),
    }


def run(baseline: Path, checkout: Path | None, case: str | None, repeats: int) -> dict:
    if sys.platform not in {"darwin", "linux"}:
        raise ValueError("peak RSS units are supported on macOS and Linux")
    if repeats <= 0:
        raise ValueError("--repeats must be positive")
    if checkout is None and case != "nested":
        raise ValueError("--checkout is required for historical sessions")
    results = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        trees = {
            name: _stage_tree(path, root / name)
            for name, path in [("baseline", baseline), ("candidate", _ROOT)]
        }
        for name in _CASES if case is None else [case]:
            with TemporaryDirectory(dir=root) as stage:
                if name == "nested":
                    data = nested(Path(stage))
                elif checkout is not None:
                    session = next(s for s in SESSIONS if s.ticker == name)
                    data = historical(Path(stage), checkout.expanduser(), session)
                results[name] = measure(trees, data, repeats)
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "repeats": repeats,
        "workloads": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Trusted Tracebook repo root.")
    parser.add_argument("--checkout", type=Path, help="Local pinned PythonMatchingEngine checkout.")
    parser.add_argument("--case", choices=_CASES)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        report = run(args.baseline, args.checkout, args.case, args.repeats)
    except (OSError, ValueError) as exc:
        print(f"Scale trial failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
