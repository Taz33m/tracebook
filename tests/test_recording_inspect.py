"""Shape discovery never needs example payloads in the generated proposal."""

import json
from io import BytesIO

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._inspect import MAX_FIELDS, inspect_shapes


def test_shape_reports_missing_nullable_and_changing_types_without_values():
    capture = BytesIO(
        b'{"order":{"qty":1,"flags":[true]},"account":"private"}\n'
        b'{"order":{"qty":1.2,"flags":false},"account":null}\n'
        b'{"order":{"qty":"1"}}'
    )
    profile = inspect_shapes(capture)
    assert profile["rows"] == 3
    fields = profile["fields"]
    assert fields["/order/qty"] == {
        "types": {"integer": 1, "number": 1, "string": 1},
        "missing": 0,
    }
    assert fields["/account"] == {"types": {"null": 1, "string": 1}, "missing": 1}
    assert fields["/order/flags"] == {"types": {"array": 1, "boolean": 1}, "missing": 1}
    assert "private" not in json.dumps(profile)


def test_field_budget_applies_across_rows():
    stream = BytesIO(b"".join(b'{"key%d":1}\n' % i for i in range(MAX_FIELDS + 1)))
    with pytest.raises(RecordingError, match=f"line {MAX_FIELDS + 1}: more than"):
        inspect_shapes(stream)
