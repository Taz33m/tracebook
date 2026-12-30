import json
from pathlib import Path

from tracebook.conformance.cli import main


def test_rust_fifo_defect_is_invisible_in_snapshot_but_visible_in_fills(tmp_path, capsys):
    fixture = Path(__file__).resolve().parents[1] / "viewer" / "affected.json"
    frame = json.loads(fixture.read_text())["frames"][-1]
    file = tmp_path / "empty.json"
    file.write_text('{"symbol":"FLASH","bids":[],"asks":[]}')
    fills = [tmp_path / name for name in ("reference", "candidate")]
    for path in fills:
        path.write_text(json.dumps(frame[path.name]["trades"]))
    args = ["diff", str(file), str(file)]
    assert main(args) == 0
    capsys.readouterr()
    assert main([*args, "--fills", *map(str, fills)]) == 1
    out = capsys.readouterr().out
    assert "Fill 1 differs" in out and "146075" in out and "185199" in out
    fills[1].write_text("[]")
    assert main([*args, "--json", "--fills", *map(str, fills)]) == 1
    assert json.loads(capsys.readouterr().out)["fills"]["first_difference"]["actual"] is None
    fills[1].write_text("[{}]")
    assert main([*args, "--fills", *map(str, fills)]) == 2
    assert "symbol" in capsys.readouterr().err


def test_fok_rejection_with_same_book_and_empty_fills(tmp_path, capsys):
    file = tmp_path / "empty.json"
    file.write_text("[]")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text('[{"status":"applied"}]')
    b.write_text('[{"status":"rejected","reason":"INVALID_ORDER","message":"native detail"}]')
    args = [
        "diff",
        str(file),
        str(file),
        "--fills",
        str(file),
        str(file),
        "--outcomes",
        str(a),
        str(b),
    ]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "Outcome 1" in out and "INVALID_ORDER" in out and "native detail" not in out
    a.write_text('[{"status":"rejected","reason":"INVALID_ORDER"}]')
    assert main(args) == 0
    a.write_text('[{"status":"rejected"}]')
    assert main(args) == 2
    assert "reason" in capsys.readouterr().err


def test_market_constraint_includes_optional_execution_evidence(tmp_path, capsys):
    book = tmp_path / "book.json"
    fills = tmp_path / "fills.json"
    book.write_text('{"bids":[],"asks":[]}')
    fills.write_text('[{"symbol":"Y","price":1,"quantity":1,"buy_order_id":1,"sell_order_id":2}]')
    args = ["diff", str(book), str(book), "--fills", str(fills), str(fills), "--symbol"]
    assert main([*args, "X"]) == 2
    error = capsys.readouterr()
    assert "fills.json" in error.err and "[0].symbol" in error.err and not error.out
    assert main([*args, "Y"]) == 0
