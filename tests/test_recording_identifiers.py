"""Exact native text stays local. Integer identities preserve equality within a run."""

from decimal import Decimal

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._identifiers import IdentifierTable


def test_first_occurrence_preserves_exact_case_padding_and_unicode_identity():
    table = IdentifierTable()
    tokens = ["001", "1", "-1", "abc", "ABC", "café", "cafe\u0301", "ORD 42", "A/B~"]
    assert [table.number(s) for s in tokens] == list(range(1, 10))
    assert [table.number(s) for s in tokens[::-1]] == list(range(9, 0, -1))
    assert table.summary() == {"mode": "first_seen", "distinct": 9}
    assert "ORD 42" not in repr(table)


@pytest.mark.parametrize(
    "token",
    [
        None,
        1,
        False,
        Decimal("1.0"),
        {"private": 1},
        ["private"],
        b"private",
        "",
        " private",
        "private ",
        "pri\nvate",
        "pri\x00vate",
        "pri\ud800vate",
    ],
)
def test_invalid_tokens_never_consume_an_identifier_or_appear_in_diagnostics(token):
    table = IdentifierTable()
    with pytest.raises(RecordingError, match="first_seen") as exc:
        table.number(token)
    assert "private" not in str(exc.value)
    assert table.number("next") == 1


def test_token_budget_counts_utf8_bytes_without_truncating():
    table = IdentifierTable()
    assert table.number("é" * 128) == 1
    with pytest.raises(RecordingError, match="256 UTF-8 bytes"):
        table.number("é" * 128 + "x")
    assert table.number("x" * 256) == 2


def test_full_namespace_can_still_reference_every_prior_identifier(monkeypatch):
    from tracebook.recording import _identifiers

    monkeypatch.setattr(_identifiers, "MAX_IDENTIFIERS", 2)
    table = IdentifierTable()
    assert [table.number(t) for t in ["a", "b", "a"]] == [1, 2, 1]
    with pytest.raises(RecordingError, match="2 distinct") as exc:
        table.number("private")
    assert "private" not in str(exc.value)
    assert table.number("b") == 2
    assert table.summary()["distinct"] == 2
