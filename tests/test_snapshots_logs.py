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
