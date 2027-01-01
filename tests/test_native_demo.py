import json
from pathlib import Path

import pytest

from tracebook import __version__
from tracebook.conformance.cli import main, short_main
from tracebook.recording import demo


def test_demo_from_empty_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert short_main(["demo"]) == 0
    assert "FILLED with one lot still on the book" in capsys.readouterr().out
    assert main(["demo", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["artifact_type"] == "tracebook.native_demo" and report["schema_version"] == 1
    assert report["tracebook_version"] == __version__ and report["reproduced"]
    assert list(report["captures"]) == ["affected", "control", "geseq", "node"]
    for name, entry in report["captures"].items():
        assert entry["report"]["consistent"] == (name != "affected")
        assert entry["reproduced"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["affected", "control", "geseq", "node"])
def test_sample_is_verbatim(name, capsysbinary):
    assert main(["demo", "--sample", name]) == 0
    output = capsysbinary.readouterr()
    assert not output.err
    if name in {"affected", "control"}:
        parent = Path(__file__).parents[1] / "integrations/scaffold_go/iceberg"
    else:
        parent = demo._SAMPLES
    assert output.out == (parent / f"{name}.jsonl").read_bytes()


def test_modified_sample_prevents_any_verdict(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(demo, "_SAMPLES", tmp_path)
    (tmp_path / "affected.jsonl").write_bytes(b"{}\n")
    assert main(["demo", "--json"]) == 2
    result = capsys.readouterr()
    assert not result.out and "capture changed" in result.err


def test_unexpected_clean_verdict_fails(monkeypatch, capsys):
    clean = demo._read("control")
    monkeypatch.setattr(demo, "_read", lambda name: clean)
    assert short_main(["demo", "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["reproduced"]
