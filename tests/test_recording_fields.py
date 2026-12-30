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


def test_reviewed_pointers_compile_before_reading_and_preserve_escaped_diagnostics(monkeypatch):
    from io import BytesIO

    from tracebook.recording import _fields, translate_recording

    mapping = {
        "schema_version": 1,
        "reviewed": True,
        "operation_field": "/meta/a~1b",
        "variants": [{"op": "clear", "value": 1, "fields": {"symbol": "/~0name/"}}],
    }
    row = b'{"meta":{"a/b":1},"~name":{"":"X"}}\n'
    native = BytesIO(row * 3 + b'{"meta":{"a/b":1},"~name":{}}')
    events = translate_recording(native, mapping)

    def forbid_reparse(_):
        pytest.fail("reviewed field paths should not be parsed on each row")

    monkeypatch.setattr(_fields, "split_path", forbid_reparse)
    assert [next(events).symbol for _ in range(3)] == ["X", "X", "X"]
    with pytest.raises(RecordingError, match=r"line 4: clear.symbol \(/~0name/\): missing"):
        next(events)


def test_discovery_cache_contains_only_bounded_paths_and_keeps_parents_distinct():
    from tracebook.recording._fields import MAX_FIELDS

    paths = {}
    for value in ("private", "later"):
        row = {"order/id": 1, "order": {"id": 2}, "trade": {"id": value}}
        fields = dict(walk(row, paths=paths))
        assert fields["/order~1id"] == 1
        assert fields["/order/id"] == 2
        assert fields["/trade/id"] == value
    assert len(paths) == 5
    assert "private" not in repr(paths)
    for index in range(MAX_FIELDS):
        assert list(walk({str(index): True}, paths=paths)) == [(f"/{index}", True)]
    assert len(paths) == MAX_FIELDS
    with pytest.raises(RecordingError, match="JSON Pointer"):
        list(walk({"x" * 510: {"id": 1}}, paths=paths))
