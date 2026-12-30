"""Publish a complete local file exclusively, keeping staged data private."""

import os
import tempfile
from pathlib import Path
from typing import Iterable


def publish_new(destination: Path, contents: Iterable[bytes]) -> None:
    if os.path.lexists(destination):
        raise FileExistsError(f"output already exists: {destination}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".tracebook-") as pending:
        pending.writelines(contents)
        pending.flush()
        try:
            os.link(pending.name, destination)
        except FileExistsError:
            raise FileExistsError(f"output already exists: {destination}") from None
