"""CSV command records preserve quoted text, source lines and exact codes."""

from io import BytesIO

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._csv import rows


def test_csv_keeps_strings_and_record_starts_across_newlines_and_bom():
    stream = BytesIO(
        b'\xef\xbb\xbf"operation","memo","sequence"\r\n'
        b'01,"first, one\r\nsecond ""T""",000002\r\n\r\n'
        b"12,plain,9007199254740993"
    )
    assert list(rows(stream)) == [
        (1, ["operation", "memo", "sequence"]),
        (2, ["01", 'first, one\r\nsecond "T"', "000002"]),
        (5, ["12", "plain", "9007199254740993"]),
    ]
    assert not stream.closed


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (b'ADD,"hidden\nmissing close', "line 2: invalid CSV"),
        (b'ADD,"hidden"tail', "line 2: invalid CSV"),
        (b'ADD,"hidden\n\xff"', "line 3: invalid UTF-8"),
        (b"ADD,hidden\x00", "line 2: unexpected NUL"),
    ],
)
def test_malformed_csv_reports_source_positions_without_data(source, error):
    with pytest.raises(RecordingError, match=error) as exc:
        list(rows(BytesIO(b"op,notes\n" + source)))
    assert "hidden" not in str(exc.value)


def test_multiline_record_cannot_bypass_the_byte_limit(monkeypatch):
    from tracebook.recording import _csv

    monkeypatch.setattr(_csv, "MAX_LINE", 12)
    with pytest.raises(RecordingError, match="line 3: CSV record exceeds"):
        list(rows(BytesIO(b'op,notes\nX,"12345\n6789"\n')))


@pytest.mark.parametrize("bad", [b'A,note"unclosed', b'A, "quoted"', b'A,xx""'])
def test_stray_quote_inside_ordinary_field_is_rejected(bad):
    with pytest.raises(RecordingError, match="line 1: unexpected quote in CSV column 2"):
        list(rows(BytesIO(bad)))


def test_column_limit_does_not_count_escaped_quotes_or_embedded_delimiters(monkeypatch):
    from tracebook.recording import _csv

    monkeypatch.setattr(_csv, "MAX_FIELDS", 2)
    assert list(rows(BytesIO(b'A,"""B,,\n,,C"""\n'))) == [(1, ["A", '"B,,\n,,C"'])]
    with pytest.raises(RecordingError, match="line 2: CSV exceeds 2 columns"):
        list(rows(BytesIO(b'A,"one\nsecond",extra')))


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ("", "expected a CSV header"),
        ("\nop,symbol\n", "no CSV commands"),
        ("op,,id\nC,X,1", "invalid CSV header at column 2"),
        ("op, id\nC,1", "invalid CSV header at column 2"),
        ("op,id,id\nC,1,2", "duplicate CSV headers in columns 2 and 3"),
        ("op,Id,ID\nC,1,2", "duplicate CSV headers"),
        ("op,ＩＤ,id\nC,1,2", "duplicate CSV headers"),
        ("op,symbol\nC", "line 2: expected 2 CSV columns, found 1"),
        ('op,symbol\nC,"T\nY"\nD,Y,1', "line 4: expected 2 CSV columns, found 3"),
    ],
)
def test_csv_shape_errors_precede_projection(data, error):
    from tracebook.recording._csv import table

    with pytest.raises(RecordingError, match=error):
        list(table(BytesIO(data.encode())))


def test_header_spelling_is_retained_after_uniqueness_checks():
    from tracebook.recording._csv import table

    data = b'MsgType,"order/id","venue~alias"\r\nA,0012,xyz'
    assert list(table(BytesIO(data))) == [
        (2, {"MsgType": "A", "order/id": "0012", "venue~alias": "xyz"})
    ]


def test_selected_format_is_independent_of_file_extension(tmp_path):
    from tracebook.recording._source import commands

    path = tmp_path / "orders.jsonl"
    path.write_bytes(b"action,symbol\nCLEAR,ABC")
    assert list(commands(path, "csv")) == [(2, {"action": "CLEAR", "symbol": "ABC"})]
    with pytest.raises(RecordingError, match="invalid JSON"):
        list(commands(path, "jsonl"))
    with pytest.raises(RecordingError, match="input_format"):
        list(commands(tmp_path / "missing", "auto"))


def test_empty_csv_cells_are_not_null_whitespace_or_missing_headers():
    from tracebook.recording._fields import MISSING, lookup
    from tracebook.recording._source import commands

    data = b'op,price,note,owner,quantity\nM,,"", ,null'
    [(_, row)] = commands(BytesIO(data), "csv")
    assert lookup(row, "/price", optional=True) is MISSING
    assert lookup(row, "/note", optional=True) is MISSING
    with pytest.raises(RecordingError, match="empty CSV cell at /price"):
        lookup(row, "/price")
    assert lookup(row, "/owner") == " "
    assert lookup(row, "/quantity") == "null"


@pytest.mark.parametrize("separator", [b";", b"\t", b"|"])
def test_unspecified_dialects_are_not_silently_guessed(separator):
    from tracebook.recording._csv import table

    data = b"op,symbol\nCLEAR,A".replace(b",", separator)
    with pytest.raises(RecordingError, match="line 1: expected comma-delimited CSV"):
        list(table(BytesIO(data)))


def test_joined_exports_cannot_turn_a_repeated_header_into_an_operation_variant():
    from tracebook.recording import propose_mapping

    source = BytesIO(b'op,symbol\nCLEAR,X\n"op","symbol"\nCLEAR,Y')
    with pytest.raises(RecordingError, match="line 3: repeated CSV header"):
        propose_mapping(source, input_format="csv")


def test_jsonl_default_explains_how_to_select_csv_without_guessing():
    from tracebook.recording import propose_mapping

    with pytest.raises(RecordingError, match="invalid JSON.*--input-format csv"):
        propose_mapping(BytesIO(b"op,symbol\nCLEAR,X"))


@pytest.mark.parametrize("quote_all", [False, True])
def test_strict_quote_guard_matches_standard_writer_on_nested_boundary_cases(quote_all):
    import csv
    from io import StringIO
    from itertools import product

    cells = ["", "X", '"', '""', ",", "\r", "\r\n", "\n", "12,13", "Y™", '""","""']
    records = list(product(cells, repeat=3))
    output = StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL if quote_all else csv.QUOTE_MINIMAL)
    writer.writerows(records)
    data = BytesIO(output.getvalue().encode("utf-8-sig"))
    expected_line = 1
    for (line, values), expected in zip(rows(data), records, strict=True):
        assert line == expected_line
        assert tuple(values) == expected
        expected_line += 1 + sum(value.count("\n") for value in expected)


@pytest.mark.parametrize("label", ["action;side", "action|side"])
def test_single_column_punctuation_can_be_quoted_or_selected_explicitly(label):
    from tracebook.recording._csv import table

    for header, required in [(f'"{label}"', ()), (label, (label,))]:
        source = BytesIO((header + "\nCANCEL").encode())
        assert list(table(source, required)) == [(2, {label: "CANCEL"})]


def test_explicit_semicolon_boundaries_apply_to_quotes_multiline_cells_and_column_limits(
    monkeypatch,
):
    from tracebook.recording import _csv

    monkeypatch.setattr(_csv, "MAX_FIELDS", 3)
    data = b'op;note;sym\nA;"first; ""two""\nthree";ABC,USD\n'
    assert list(_csv.table(BytesIO(data), delimiter=";")) == [
        (2, {"op": "A", "note": 'first; "two"\nthree', "sym": "ABC,USD"})
    ]
    with pytest.raises(RecordingError, match="expected comma-delimited CSV.*csv-semicolon"):
        list(_csv.table(BytesIO(data)))
    with pytest.raises(RecordingError, match="expected semicolon-delimited CSV"):
        list(_csv.table(BytesIO(b"op,sym\nA,USD"), delimiter=";"))
    with pytest.raises(RecordingError, match="unexpected quote.*column 2"):
        list(_csv.table(BytesIO(b'op;note\nA,one;oops,"stray"'), delimiter=";"))


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_unquoted_column_guard_respects_continuations_and_reports_late_width_errors(
    delimiter, monkeypatch
):
    from tracebook.recording import _csv

    monkeypatch.setattr(_csv, "MAX_FIELDS", 3)
    text = 'a,b,c\nX,"first\n,,,,,\nlast",42\nA,B,C\n1,2,3,4\n'.replace(",", delimiter)
    stream = rows(BytesIO(text.encode()), delimiter)
    assert next(stream) == (1, ["a", "b", "c"])
    assert next(stream) == (2, ["X", f"first\n{delimiter * 5}\nlast", "42"])
    assert next(stream) == (5, ["A", "B", "C"])
    with pytest.raises(RecordingError, match="line 6: CSV exceeds 3 columns"):
        next(stream)
