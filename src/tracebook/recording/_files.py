"""Load the exact mapping checked by the recording and starter commands."""

from __future__ import annotations

import codecs
from pathlib import Path

from ._input import RecordingError, decode_object, open_source

MAX_MAPPING = 8 * 1024 * 1024


def mapping_file(path: Path) -> tuple[dict, bytes]:
    with open_source(path) as handle:
        data = handle.read(MAX_MAPPING + 1)
    if len(data) > MAX_MAPPING:
        raise RecordingError(f"mapping exceeds {MAX_MAPPING} bytes")
    encoded = data.removeprefix(codecs.BOM_UTF8)
    return decode_object(encoded, "mapping"), encoded
