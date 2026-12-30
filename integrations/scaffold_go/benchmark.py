"""Compare complete in-process observations using the same rendered Go support."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import tempfile

from tracebook.scaffold.go import render

HERE = Path(__file__).resolve().parent
INTREPID = HERE.parent / "intrepid_orderbook"
CRYPTON = HERE / "crypton"


def benchmark(binding: Path, pins: Path) -> None:
    print(f"Binding {binding}", flush=True)
    with tempfile.TemporaryDirectory() as project:
        root = Path(project)
        for name, data in render().items():
            (root / name).write_bytes(data)
        for name in ("go.mod", "go.sum"):
            shutil.copyfile(pins / name, root / name)
        shutil.copyfile(binding, root / "engine.go")
        shutil.copyfile(HERE / "benchmark_test.go", root / "benchmark_test.go")
        subprocess.run(  # nosec B603 B607
            [
                "go",
                "test",
                "-mod=readonly",
                "-run=^$",
                "-bench=^BenchmarkObserveReplace$",
                "-cpu=1",
                "-count=5",
                "-benchtime=200ms",
                ".",
            ],
            cwd=root,
            env={**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOPROXY": "off"},
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, help="Also run this earlier Intrepid engine.go.")
    args = parser.parse_args()
    if args.before:
        benchmark(args.before, INTREPID)
    benchmark(HERE / "engine.go", INTREPID)
    benchmark(CRYPTON / "engine.go", CRYPTON)


if __name__ == "__main__":
    main()
