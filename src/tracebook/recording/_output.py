"""Publish only complete results from a recording, including on stdout."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from ._input import RecordingError


def publish(lines: Iterable[bytes], output: str | None) -> None:
    if output in (None, "-"):
        # A late unknown variant must not leave a valid-looking trace prefix.
        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as staged:
            # Some supported Pythons check writelines() for rollover only at EOF.
            for line in lines:
                staged.write(line)
            staged.seek(0)
            shutil.copyfileobj(staged, sys.stdout.buffer)
        return
    destination = Path(output).expanduser()
    if os.path.lexists(destination):
        raise RecordingError(f"output already exists: {destination}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".tracebook-") as pending:
        pending.writelines(lines)
        pending.flush()
        try:
            os.link(pending.name, destination)
        except FileExistsError:
            raise RecordingError(f"output already exists: {destination}") from None
