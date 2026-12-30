import json

from tracebook.conformance.cli import main


def test_local_diff_finds_an_extra_ask_and_reports_gaps(tmp_path, capsys):
    x, y = tmp_path / "old.json", tmp_path / "new.json"
    book = dict(symbol="BTCUSD", bids=[], asks=[dict(price=100, quantity=6, order_id=2)])
    x.write_text(json.dumps(book))
    book["asks"].append(dict(price=100, quantity=4, order_id=3))
    y.write_text(json.dumps(book))
    args = ["diff", str(x), str(y)]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "BTCUSD ASK @ 100" in out and "unexpected orders 3" in out and "fills" in out
    assert main([*args, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["differences"][0]["actual"]["quantity"] == "10"
    assert main(["diff", str(x), str(x)]) == 0
    capsys.readouterr()
    y.write_text("{}")
    assert main(args) == 2
    output = capsys.readouterr()
    assert "new.json" in output.err and "symbol" in output.err and not output.out
