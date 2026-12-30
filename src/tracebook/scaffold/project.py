"""Stage and publish a starter without replacing a user's work."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from ..conformance._publish import publication_parent, publish_directory


def publish(destination: Path, files: dict[str, bytes]) -> Path:
    output = destination.expanduser().absolute()
    if output.is_symlink() or output.exists():
        raise ValueError(f"adapter directory already exists: {output}")
    if not files:
        raise ValueError("no adapter project files supplied")
    for name in files:
        path = PurePosixPath(name)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or path.as_posix() != name
        ):
            raise ValueError(f"invalid project path {name!r}")
    parent = output.parent.resolve()
    target = parent / output.name
    with (
        publication_parent(parent) as fd,
        TemporaryDirectory(dir=parent, prefix=".adapter-") as tmp,
    ):
        root = Path(tmp)
        for name, data in files.items():
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as stream:
                stream.write(data)
        if not os.path.samestat(parent.stat(), os.fstat(fd)):
            raise ValueError("adapter destination changed during setup")
        publish_directory(root, target, fd)
    return target


def combine(*parts: dict[str, bytes]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for part in parts:
        if duplicate := part.keys() & files.keys():
            raise ValueError(f"conflicting project file {min(duplicate)!r}")
        files.update(part)
    return files
