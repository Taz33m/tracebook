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
