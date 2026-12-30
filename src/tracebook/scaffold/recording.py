"""Create an unapproved field map without copying raw events into a project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import BinaryIO

from ..recording import propose_mapping
from ..recording.cli import MAX_MAPPING


def recording_files(source: Path | BinaryIO, operation_field: str | None) -> dict[str, bytes]:
    draft = propose_mapping(source, operation_field=operation_field)
    if draft["operation_field"] is None:
        raise ValueError("no unique operation selector, inspect first or set --operation-field")
    encoded = (json.dumps(draft, indent=2, ensure_ascii=True) + "\n").encode()
    if len(encoded) > MAX_MAPPING:
        raise ValueError("mapping too large, provide a smaller representative recording")
    return {"mapping.json": encoded}
