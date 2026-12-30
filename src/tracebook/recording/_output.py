"""Publish only complete results from a recording, including on stdout."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from ._input import RecordingError


def verify_trace(lines: Iterable[bytes], expected: str | None) -> Iterable[bytes]:
    """Check the digest inside the publication boundary, even for stdin to stdout."""
    if expected is None:
        yield from lines
        return
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", expected):
        raise RecordingError("--expect-trace requires sha256: followed by 64 lowercase hex digits")
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line)
        yield line
    if expected != "sha256:" + digest.hexdigest():
        raise RecordingError(
            "trace differs from checked translation, review the capture and mapping"
        )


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
