import json

from tracebook.conformance.cli import main


def test_local_diff_finds_an_extra_ask_and_reports_gaps(tmp_path, capsys):
    x, y = tmp_path / "old.json", tmp_path / "new.json"
    book: dict = dict(symbol="BTCUSD", bids=[], asks=[dict(price=100, quantity=6, order_id=2)])
    x.write_text(json.dumps(book))
    book["asks"].append(dict(price=100, quantity=4, order_id=3))
    y.write_text(json.dumps(book))
    args = ["diff", str(x), str(y)]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "BTCUSD ASK @ 100" in out and "unexpected order 3" in out and "fills" in out
    assert main([*args, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["differences"][0]["actual"]["quantity"] == "10"
    assert main(["diff", str(x), str(x)]) == 0
    capsys.readouterr()
    y.write_text("{}")
    assert main(args) == 2
    output = capsys.readouterr()
    assert "new.json" in output.err and "symbol" in output.err and not output.out


def test_local_csv_to_json_and_bom(tmp_path, capsys):
    a, b = tmp_path / "old.CSV", tmp_path / "new.json"
    a.write_bytes(b'\xef\xbb\xbfsymbol,side,price,quantity,order_id\r\n"X,Y",buy,1,2,001\r\n')
    b.write_text('[{"symbol":"X,Y","side":"bid","price":1,"quantity":2,"order_id":"001"}]')
    assert main(["diff", str(a), str(b)]) == 0
    assert "priority" in capsys.readouterr().out
    for text in [
        "a,b",
        "symbol,side,price,price,quantity",
        "symbol,side,price,quantity\nX,bid,1",
        'symbol,side,price,quantity\nX,bid,"1,2',
    ]:
        a.write_text(text)
        assert main(["diff", str(a), str(b)]) == 2
        assert "old.CSV" in capsys.readouterr().err


def test_independent_column_maps_and_exact_remaining_quantity(tmp_path, capsys):
    left, right = tmp_path / "left.csv", tmp_path / "right.json"
    mapping = tmp_path / "map.json"
    left.write_text("pair,side,px,qty,id\nX,bid,3,5,9\n")
    right.write_text(
        '[{"symbol":"X","side":"buy","price":3,"remaining_quantity":5,'
        '"quantity":95,"order_id":9}]'
    )
    mapping.write_text('{"symbol":"pair","price":"px","quantity":"qty","order_id":"id"}')
    args = ["diff", str(left), str(right), "--expected-map", str(mapping)]
    assert main(args) == 0
    capsys.readouterr()
    for bad in (
        '{"symbol":"pair","quantity":"unknown"}',
        '{"price":"quantity"}',
        '{"size":"quantity"}',
        '{"symbol":"pair","price":"px","order_id":"oid"}',
    ):
        mapping.write_text(bad)
        assert main(args) == 2
        assert capsys.readouterr().err


def test_preserve_name_of_installed_command_in_help(capsys):
    from tracebook.conformance.cli import short_main
    import pytest

    for command, name in [(short_main, "tracebook"), (main, "tracebook-conformance")]:
        with pytest.raises(SystemExit) as exit:
            command(["diff", "--help"])
        assert exit.value.code == 0
        assert f"usage: {name} diff" in capsys.readouterr().out


def test_stream_one_side_without_temporary_files(tmp_path, capsys, monkeypatch):
    import io
    import sys

    book = tmp_path / "book.json"
    book.write_text('{"symbol":"Y","asks":[[1,2]],"bids":[]}')
    monkeypatch.setattr(sys, "stdin", io.StringIO("symbol,side,price,quantity\nY,ask,1,2\n"))
    assert main(["diff", str(book), "-"]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO("  " + book.read_text()))
    assert main(["diff", "-", str(book)]) == 0
    assert main(["diff", "-", "-"]) == 2
    assert "stdin" in capsys.readouterr().err


def test_supply_a_single_symbol_for_csv_and_nested_exports_without_masking_conflicts(
    tmp_path, capsys
):
    a = tmp_path / "book.csv"
    b = tmp_path / "book.json"
    a.write_text("side,price,quantity\nbuy,1,2")
    b.write_text('{"bids":[[1,2]],"asks":[]}')
    args = ["diff", str(a), str(b), "--symbol", "X"]
    assert main(args) == 0
    b.write_text('[{"symbol":"Y","side":"buy","price":1,"quantity":2}]')
    assert main(args) == 2
    assert "does not agree" in capsys.readouterr().err
    a.write_text("side,price,quantity\n")
    b.write_text('{"bids":[],"asks":[]}')
    assert main(args) == 0


def test_human_summary_can_be_bounded_without_losing_machine_evidence(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text('{"symbol":"X","bids":[[2,1],[8,2],[5,1]],"asks":[[9,1]]}')
    b.write_text("[]")
    args = ["diff", str(a), str(b), "--limit", "1"]
    assert main(args) == 1
    text = capsys.readouterr().out
    assert "X BID @ 8" in text and "X ASK" not in text and "3 more changed" in text
    assert main([*args, "--json"]) == 1
    assert len(json.loads(capsys.readouterr().out)["differences"]) == 4
    assert main([*args[:-1], "0"]) == 2


def test_depth_cutoff_validates_every_row_and_keeps_same_price_orders(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    original = [
        dict(symbol="X", side="buy", order_id=i, price=p, quantity=1)
        for i, p in [(1, 3), (2, 3), (3, 3), (4, 2)]
    ]
    a.write_text(json.dumps(original))
    b.write_text(json.dumps([original[i] for i in (0, 2, 1)]))
    args = ["diff", str(a), str(b), "--levels-per-side", "1"]
    assert main(args) == 1
    assert "shared position 2" in capsys.readouterr().out
    b.write_text(json.dumps([*original, dict(original[-1], price=1)]))
    assert main(args) == 2
    assert "duplicate order_id" in capsys.readouterr().err


def test_native_units_round_trip_as_decimal_text_without_local_paths(tmp_path, capsys):
    actual, expected = tmp_path / "native", tmp_path / "market"
    spec = tmp_path / "source-layout.json"
    actual.write_text('{"data":{"symbol":"X","asks":[{"price":4,"qty":23}],"bids":[]}}')
    expected.write_text('{"symbol":"X","asks":[[1,"0.0023"]],"bids":[]}')
    spec.write_text(
        '{"book":"data","fields":{"quantity":"qty"},"price_unit":0.25,"quantity_unit":1e-4}'
    )
    args = ["diff", str(expected), str(actual), "--actual-map", str(spec)]
    assert main([*args, "--json"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) not in out
    options = json.loads(out)["projections"]
    assert options == {
        "actual": {
            "fields": {"quantity": "qty"},
            "book": "data",
            "price_unit": "0.25",
            "quantity_unit": "0.0001",
        }
    }
    spec.write_text(json.dumps(options["actual"]))
    assert main(args) == 0
    assert (
        "Actual  quantity from qty, price_unit 0.25, quantity_unit 0.0001"
        in capsys.readouterr().out
    )


def test_bad_map_points_to_its_own_file(tmp_path, capsys):
    source = tmp_path / "source.json"
    source.write_text("[]")
    bad_map = tmp_path / "bad-map.json"
    bad_map.write_text('{"quantity_unit":1,"quantity_unit":2}')
    assert main(["diff", str(source), str(source), "--actual-map", str(bad_map)]) == 2
    error = capsys.readouterr()
    assert "bad-map.json" in error.err and "duplicate field" in error.err and not error.out
