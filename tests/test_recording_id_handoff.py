"""Verified starter projects must honor the same identifier rules as record translate."""

import json
import shlex
from pathlib import Path

import pytest

from tracebook.conformance.cli import main
from tracebook.recording._source import INPUT_FORMATS
from tracebook.scaffold.cli import RENDERERS

BASE = Path(__file__).resolve().parents[1] / "examples/recording/ids"
MAPPING = BASE / "reviewed.json"
EXPECTED = BASE / "expected.jsonl"
TOKENS = (b"c019b003-4c6d-4dcc-9800-6d3e3fdf1edf", b"Desk-A", b"Desk-B", b"0007")


@pytest.mark.parametrize("language", sorted(RENDERERS))
@pytest.mark.parametrize("kind", INPUT_FORMATS)
def test_starter_guide_reproduces_the_same_checked_identifier_trace(
    tmp_path, monkeypatch, capsysbinary, language, kind
):
    source = BASE / "commands.jsonl"
    if kind == "csv":
        source = BASE / "commands.csv"
    elif kind == "csv-semicolon":
        source = tmp_path / "native.csv"
        source.write_bytes((BASE / "commands.csv").read_bytes().replace(b",", b";"))
    direct = [str(source), "--input-format", kind, "--mapping", str(MAPPING)]
    fixture = ["--expected", str(EXPECTED)]
    assert main(["record", "check", *direct, *fixture]) == 0
    checked = capsysbinary.readouterr().out
    assert json.loads(checked)["identifiers"]["owner"]["distinct"] == 2
    assert main(["record", "translate", *direct]) == 0
    translated = capsysbinary.readouterr().out
    assert translated == EXPECTED.read_bytes()

    project = tmp_path / "adapter"
    assert (
        main(
            [
                "scaffold",
                language,
                str(project),
                "--from-recording",
                str(source),
                "--recording-format",
                kind,
                "--reviewed-map",
                str(MAPPING),
                *fixture,
            ]
        )
        == 0
    )
    assert (project / "mapping.json").read_bytes() == MAPPING.read_bytes()
    assert (project / "recording-check.json").read_bytes() == checked
    monkeypatch.chdir(project)
    steps = Path("GETTING_STARTED.md").read_text().splitlines()
    [command] = [
        shlex.split(line)[1:] for line in steps if line.startswith("tracebook record translate ")
    ]
    assert command[command.index("--expect-trace") + 1] == json.loads(checked)["trace_sha256"]
    command[2] = str(source)
    assert main(command) == 0
    assert Path("native.jsonl").read_bytes() == translated
    output = capsysbinary.readouterr()
    artifacts = [p.read_bytes() for p in project.rglob("*") if p.is_file()]
    for data in [output.out, output.err, *artifacts]:
        assert all(token not in data for token in TOKENS)


def test_mixed_json_identifier_at_end_prevents_starter_publication(tmp_path, capsys):
    source = tmp_path / "bad.jsonl"
    source.write_bytes(
        (BASE / "commands.jsonl").read_bytes() + b'{"action":"DELETE","market":"AAA","target":1}\n'
    )
    project = tmp_path / "adapter"
    assert (
        main(
            [
                "scaffold",
                "python",
                str(project),
                "--from-recording",
                str(source),
                "--reviewed-map",
                str(MAPPING),
            ]
        )
        == 2
    )
    assert (
        "line 11: cancel.order_id (/target): first_seen requires a text" in capsys.readouterr().err
    )
    assert not project.exists()
