"""Build a temporary, pinned Go starter from packaged bytes with downloads disabled."""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import tempfile
from typing import Iterator

from tracebook.conformance import ExternalProcessAdapterFactory
from tracebook.scaffold.go import render


@contextmanager
def native_engine(*, crypton: bool = False) -> Iterator[ExternalProcessAdapterFactory]:
    root = Path(__file__).resolve().parents[1]
    binding = root / "scaffold_go"
    pins = root / "intrepid_orderbook"
    if crypton:
        binding = pins = binding / "crypton"
    with tempfile.TemporaryDirectory(prefix="starter-controls-") as directory:
        project = Path(directory)
        for name, data in render().items():
            (project / name).write_bytes(data)
        shutil.copyfile(binding / "engine.go", project / "engine.go")
        for name in ("go.mod", "go.sum"):
            shutil.copyfile(pins / name, project / name)
        binary = project / "adapter"
        subprocess.run(  # nosec B603 B607
            ["go", "build", "-mod=readonly", "-o", binary, "."],
            cwd=project,
            env={**os.environ, "GOPROXY": "off", "GOTOOLCHAIN": "local", "GOWORK": "off"},
            check=True,
            timeout=120,
        )
        yield ExternalProcessAdapterFactory([str(binary)])
