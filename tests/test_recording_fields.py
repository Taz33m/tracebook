"""Native paths distinguish nested objects from literal separators."""

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._fields import lookup, split_path, walk


def test_discovered_pointers_round_trip_without_aliasing():
    row = {"": {"~1": False}, "order/id": 1, "order": {"id": None}, "list": [{"id": 1}]}
    fields = dict(walk(row))
    assert list(fields) == ["/", "//~01", "/order~1id", "/order", "/order/id", "/list"]
    for path, value in fields.items():
        assert lookup(row, path) is value
    with pytest.raises(RecordingError, match="missing field at /list/0"):
        lookup(row, "/list/0")
    with pytest.raises(RecordingError, match="missing field at /order/missing"):
        lookup(row, "/order/missing")


@pytest.mark.parametrize("path", ["", "id", None, "/~", "/~2", "/\n", "/" * 17, "/" + "x" * 512])
def test_unsafe_or_ambiguous_pointers_fail(path):
    with pytest.raises(RecordingError, match="JSON Pointer"):
        split_path(path)
