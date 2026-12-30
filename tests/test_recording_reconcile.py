"""Resolve observed IDs from a reviewed capture, never from the book's traversal order."""

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._identifiers import IdentifierTable


def test_book_lookup_is_read_only_even_for_padded_numeric_literals(monkeypatch):
    from tracebook.recording import _identifiers

    monkeypatch.setattr(_identifiers, "MAX_IDENTIFIERS", 3)
    table = IdentifierTable()
    with pytest.raises(RecordingError, match="unknown identifier"):
        table.lookup("01")
    assert [table.number(label) for label in ["01", "1", "B"]] == [1, 2, 3]
    assert [table.lookup(label) for label in ["B", "1", "01", "1"]] == [3, 2, 1, 2]
    for token in ["private", "b", 1, None, " private", "é" * 129]:
        with pytest.raises(RecordingError) as exc:
            table.lookup(token)
        assert "private" not in str(exc.value)
    assert table.summary() == {"mode": "first_seen", "distinct": 3}


def test_numbering_uses_entire_checked_stream_including_nonresting_references():
    from io import BytesIO
    import json
    from pathlib import Path
    from tracebook.recording import check_recording
    from tracebook.recording._reconcile import _numbering

    base = Path(__file__).resolve().parents[1] / "examples/recording/ids"
    rules = json.loads((base / "reviewed.json").read_bytes())
    data = (base / "commands.jsonl").read_bytes()
    capture = b'{"action":"DELETE","market":"AAA","target":"absent"}\n' + data
    receipt = check_recording(BytesIO(capture), rules)
    stream = BytesIO(capture)
    state = _numbering(stream, rules, expect_trace=receipt["trace_sha256"])
    assert not stream.closed and stream.tell() == len(capture)
    assert state.events == 11
    assert state.tables["order_id"].lookup("absent") == 1
    assert state.tables["order_id"].lookup("0007") == 3
    assert state.tables["owner"].lookup("Desk-B") == 2
    with pytest.raises(RecordingError, match="trace differs"):
        _numbering(BytesIO(data), rules, expect_trace=receipt["trace_sha256"])
    with pytest.raises(RecordingError, match="line 12: unmapped operation"):
        _numbering(BytesIO(capture + b'{"action":"bad"}\n'), rules)
    del rules["identifiers"]
    untouched = BytesIO(data)
    with pytest.raises(RecordingError, match="reconcile requires a reviewed first_seen"):
        _numbering(untouched, rules)
    assert untouched.tell() == 0
