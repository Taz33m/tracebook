import pytest

from tracebook.conformance.cli import main


@pytest.mark.parametrize("output", [[], ["--json"]])
@pytest.mark.parametrize("size,code", [(2, 0), (3, 1)])
def test_html_is_optional_and_keeps_exit_status_and_stdout(tmp_path, capsys, output, size, code):
    a, b, result = [tmp_path / name for name in ("a.csv", "b.csv", "report file.html")]
    for path, qty in [(a, 2), (b, size)]:
        path.write_text(f"symbol,side,price,quantity\nX,bid,10,{qty}\n")
    args = ["diff", str(a), str(b), *output]
    assert main(args) == code
    before = capsys.readouterr()
    assert main([*args, "--html", str(result)]) == code
    assert capsys.readouterr() == before
    assert result.stat().st_mode & 0o077 == 0
    page = result.read_text()
    assert str(tmp_path) not in page and ("Books differ" in page) == bool(code)
    assert main([*args, "--html", str(result)]) == 2
    assert "already exists" in capsys.readouterr().err and result.read_text() == page


def test_report_never_overwrites_the_input_or_competes_for_stdout(tmp_path, capsys):
    path = tmp_path / "input.csv"
    content = "symbol,side,price,quantity\nA,bid,1,2\n"
    path.write_text(content)
    for name in (str(path), "-"):
        assert main(["diff", str(path), str(path), "--html", name]) == 2
        assert not capsys.readouterr().out
        assert path.read_text() == content


def test_report_preserves_the_measured_go_difference_and_rejects_late_truncation(tmp_path, capsys):
    from pathlib import Path

    root = Path(__file__).parents[1] / "examples/snapshots"
    trace = root / "series/pro-rata.jsonl"
    actual = root / "series/fine.jsonl"
    expected = tmp_path / "reference.jsonl"
    assert main(["snapshot", str(trace), "--algorithm", "pro_rata", "--emit", "frames"]) == 0
    expected.write_text(capsys.readouterr().out)
    result = tmp_path / "difference.html"
    args = [
        "diff",
        "--frames",
        str(expected),
        str(actual),
        "--html",
        str(result),
        "--actual-map",
        str(root / "go/checkpoint-map.json"),
        "--expect-last",
    ]
    assert main([*args, "5"]) == 2
    assert not result.exists() and not capsys.readouterr().out
    assert main([*args, "4"]) == 1
    page = result.read_text()
    for observation in (
        "First difference at event 3",
        "Event 4</strong>Final match",
        "remaining_qty",
        "0.666666666667",
        "-0.000000666667",
        "+0.000000666667",
    ):
        assert observation in page
