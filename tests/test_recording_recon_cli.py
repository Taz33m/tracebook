"""One command scans the recording and publishes an independent observed book."""

import json
from pathlib import Path

from tracebook.conformance.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recording/ids"
RULES = ["--mapping", str(EXAMPLE / "reviewed.json")]
COMMANDS = EXAMPLE / "commands.jsonl"
UUID = "c019b003-4c6d-4dcc-9800-6d3e3fdf1edf"


def test_resolve_complete_native_book_for_diff_with_explicit_both_pins(tmp_path, capsysbinary):
    data = tmp_path / "native.csv"
    data.write_text("market,side,price,quantity,client,desk\nAAA,B,100,3,0007,Desk-B\n")
    columns = tmp_path / "map"
    columns.write_text(
        json.dumps(
            dict(
                fields=dict(order_id="client", owner="desk", symbol="market"),
                side_values=dict(B="bid", S="ask"),
            )
        )
    )
    assert main(["record", "check", str(COMMANDS), *RULES, "--include-source-digest"]) == 0
    check = json.loads(capsysbinary.readouterr().out)
    args = [
        "record",
        "reconcile",
        str(COMMANDS),
        str(data),
        *RULES,
        "--actual-map",
        str(columns),
        "--expect-trace",
        check["trace_sha256"],
        "--expect-source",
        check["source_sha256"],
    ]
    assert main(args) == 0
    observed = capsysbinary.readouterr()
    assert not observed.err
    assert json.loads(observed.out) == {
        "books": [
            {
                "symbol": "AAA",
                "bids": [dict(order_id=2, owner=2, price="100", remaining_quantity="3")],
                "asks": [],
            }
        ]
    }
    output = tmp_path / "resolved.json"
    assert main([*args, "--output", str(output)]) == 0
    assert output.read_bytes() == observed.out and not capsysbinary.readouterr().out
    # The actual final recording has no resting orders. Resolving a known stale
    # order must preserve the difference for the separate book comparison.
    assert main(["snapshot", str(EXAMPLE / "expected.jsonl")]) == 0
    expected = tmp_path / "expected.json"
    expected.write_bytes(capsysbinary.readouterr().out)
    assert main(["diff", str(expected), str(output), "--json"]) == 1
    report = json.loads(capsysbinary.readouterr().out)
    assert report["differences"][0]["queue"]["unexpected"] == ["2"]


def test_book_and_capture_cannot_be_the_same_file_or_pipe(tmp_path, capsys):
    import os
    from shutil import copyfile

    source = tmp_path / "native"
    copyfile(COMMANDS, source)
    alias = tmp_path / "same"
    os.link(source, alias)
    assert main(["record", "reconcile", "-", "-", *RULES]) == 2
    assert "only one" in capsys.readouterr().err
    for book in (source, alias):
        assert main(["record", "reconcile", str(source), str(book), *RULES]) == 2
        message = capsys.readouterr()
        assert "independent" in message.err and not message.out


def test_stdin_can_supply_either_capture_or_book_and_stays_open(
    tmp_path, monkeypatch, capsysbinary
):
    import sys
    from io import BytesIO
    from types import SimpleNamespace

    paired = {"order_id": "0007", "owner": "Desk-A", "price": 100, "quantity": 3, "side": "buy"}
    path = tmp_path / "book.json"
    path.write_text(json.dumps([paired]))

    def run(source, book, payload):
        pipe = BytesIO(payload)
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=pipe))
        assert main(["record", "reconcile", str(source), str(book), *RULES, "--symbol", "AAA"]) == 0
        assert not pipe.closed and pipe.tell() == len(payload)
        return capsysbinary.readouterr().out

    expected = run("-", path, COMMANDS.read_bytes())
    assert run(COMMANDS, "-", b"\xef\xbb\xbf" + path.read_bytes()) == expected
    csv = b"order_id,owner,price,quantity,side\r\n0007,Desk-A,100,3,bid\r\n"
    assert run(COMMANDS, "-", csv) == expected


def test_late_unknown_id_validation_and_broken_pins_publish_no_partial_book(tmp_path, capsysbinary):
    native = tmp_path / "observed.json"
    output = tmp_path / "projected.json"
    args = ["record", "reconcile", str(COMMANDS), str(native), *RULES]
    row = dict(order_id=UUID, owner="Desk-B", side="buy", price=1, quantity=1, symbol="X")
    pin = "sha256:" + "0" * 64
    for change, flags, diagnostic in [
        (dict(order_id="private-extra"), [], b"order_id: unknown identifier"),
        (dict(order_id="7", owner="private-owner"), [], b"owner: unknown identifier"),
        (dict(order_id=1), [], b"first_seen requires a text"),
        (dict(order_id="7", owner=None), ["--anonymous-missing-owner"], b"first_seen requires"),
        ({}, ["--expect-trace", pin], b"trace differs"),
        ({}, ["--expect-source", pin], b"source bytes differ"),
    ]:
        native.write_text(json.dumps([row, {**row, **change}]))
        for dest in ([], ["--output", str(output)]):
            assert main([*args, *flags, *dest]) == 2
            response = capsysbinary.readouterr()
            assert not response.out and diagnostic in response.err
            assert all(
                marker not in response.err for marker in (b"private", UUID.encode(), b"Desk-")
            )
            assert list(tmp_path.iterdir()) == [native]

    native.write_text(json.dumps([row]))
    output.write_bytes(b"untouched")
    assert main([*args, "--output", str(output)]) == 2
    assert output.read_bytes() == b"untouched"


def test_unusable_projection_fails_before_reading_the_native_pipe(tmp_path, monkeypatch, capsys):
    import sys
    from io import BytesIO
    from types import SimpleNamespace

    source = BytesIO(COMMANDS.read_bytes())
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=source))
    columns = tmp_path / "columns.json"
    book = tmp_path / "resting.csv"
    args = ["record", "reconcile", "-", str(book), *RULES]
    for mapping, diagnostic in [
        ({"price_keys": True}, "depth only"),
        ({"rows": "private"}, "require a JSON export"),
        ({"order_id": "private", "owner": "private"}, "invalid --actual-map"),
    ]:
        columns.write_text(json.dumps(mapping))
        assert main([*args, "--actual-map", str(columns)]) == 2
        message = capsys.readouterr()
        assert diagnostic in message.err and "private" not in message.err
    assert main([*args, "--symbol", " "]) == 2
    assert "--symbol" in capsys.readouterr().err
    assert source.tell() == 0


def test_invalid_book_encoding_and_absent_client_id_are_actionable(tmp_path, capsys):
    path = tmp_path / "book.json"
    args = ["record", "reconcile", str(COMMANDS), str(path), *RULES]
    for data, diagnostic in [
        (b'[{"private":"\xff"}]', "invalid UTF-8 in observed book"),
        (b'[{"symbol":"X","price":5,"side":"buy","quantity":1}]', "missing observed order_id"),
    ]:
        path.write_bytes(data)
        assert main(args) == 2
        output = capsys.readouterr()
        assert not output.out and "private" not in output.err and diagnostic in output.err


def test_command_delimiter_never_changes_the_export_dialect_or_the_text_ids(tmp_path, capsysbinary):
    source = tmp_path / "commands.txt"
    data = (
        "action;market;clientOrderId;participantId;side;price;qty;target;removed;remaining\r\n"
        'ADD;AAA;"left;side";"desk,blue";BUY;10;4;;;\r\n'
        'ADD;AAA;1;"desk,blue";BUY;10;3;;;\r\n'
        'DELETE;AAA;;;;;;"left;side";;\r\n'
    )
    source.write_bytes(data.encode("utf-8-sig"))
    flags = [*RULES, "--input-format", "csv-semicolon"]
    assert main(["record", "check", str(source), *flags, "--include-source-digest"]) == 0
    report = json.loads(capsysbinary.readouterr().out)
    book = tmp_path / "resting.csv"
    book.write_bytes(
        ("symbol,side,order_id,owner,price,quantity\r\n" 'AAA,BID,1,"desk,blue",10,3\r\n').encode(
            "utf-8-sig"
        )
    )
    args = [
        "record",
        "reconcile",
        str(source),
        str(book),
        *flags,
        "--expect-source",
        report["source_sha256"],
        "--expect-trace",
        report["trace_sha256"],
    ]
    assert main(args) == 0
    assert json.loads(capsysbinary.readouterr().out) == {
        "books": [
            dict(
                symbol="AAA",
                asks=[],
                bids=[dict(order_id=2, owner=1, price="10", remaining_quantity="3")],
            )
        ]
    }
    source.write_bytes(source.read_bytes() + b'ADD;AAA;"unterminated')
    assert main(args) == 2
    result = capsysbinary.readouterr()
    assert b"line 5" in result.err and b"unterminated" not in result.err and not result.out
