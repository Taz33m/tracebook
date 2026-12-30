"""Install a complete directory with a single, exclusive filesystem operation."""

from __future__ import annotations

import errno
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .model import ConformanceError

# Both libc entry points take two (directory descriptor, name) pairs and flags.
_EXCLUSIVE_RENAME = {
    "linux": ("renameat2", 1),  # RENAME_NOREPLACE in linux/fs.h
    "darwin": ("renameatx_np", 4),  # RENAME_EXCL in sys/stdio.h
}


@contextmanager
def publication_parent(parent: Path) -> Iterator[int]:
    """Keep the output parent open so a replacement cannot redirect publication."""
    directory = getattr(os, "O_DIRECTORY", None)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if (
        directory is None
        or nofollow is None
        or os.open not in getattr(os, "supports_dir_fd", ())
        or sys.platform not in _EXCLUSIVE_RENAME
    ):
        raise ConformanceError(
            "exclusive output requires descriptor-relative directories on Linux or macOS"
        )
    parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(parent, os.O_RDONLY | directory | nofollow)
    try:
        yield fd
    finally:
        os.close(fd)


def publish_directory(source: Path, destination: Path, parent_fd: int) -> None:
    """Never replace a competing output, even if it is an empty directory."""
    symbol, flag = _EXCLUSIVE_RENAME[sys.platform]
    try:
        import ctypes

        rename = getattr(ctypes.CDLL(None, use_errno=True), symbol)
    except (ImportError, AttributeError, OSError) as exc:
        raise ConformanceError(f"exclusive output requires {symbol} support") from exc
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    # Absolute source paths ignore the first descriptor. Only the final name
    # is interpreted relative to the already-open destination parent.
    origin = os.fsencode(source.absolute())
    name = os.fsencode(destination.name)
    if not name or 0 in origin or 0 in name:
        raise ConformanceError("invalid output directory name")
    if rename(parent_fd, origin, parent_fd, name, flag) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise ConformanceError(f"output already exists: {destination}")
        raise ConformanceError(f"cannot publish {destination} exclusively: {os.strerror(error)}")
