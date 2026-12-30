"""Use argparse registration without requiring a separately installed CLI."""

import argparse
import io
import json
import sys

import pytest

from tracebook.recording import RecordingError
from tracebook.recording.cli import add_commands, run


def record(*args):
    parser = argparse.ArgumentParser(prog="tracebook-conformance")
    add_commands(parser.add_subparsers(dest="command", required=True))
    namespace = parser.parse_args(["record", *map(str, args)])
    assert namespace.command == "record"
    return run(namespace)


def test_inspect_standard_input_and_output_preserve_machine_readability(monkeypatch, capsys):
    native = b'{"header":{"code":"C"},"sym":"private"}\n'
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(native)))
    assert record("inspect", "-", "--operation-field", "/header/code") == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["variants"][0]["value"] == "C"
    assert "private" not in out + err
    assert "Review every variant" in err


def test_inspect_ambiguous_file_reports_how_to_continue(tmp_path, capsys):
    path = tmp_path / "events"
    path.write_text('{"type":"L","action":"submit"}')
    output = tmp_path / "draft.json"
    assert record("inspect", path, "--output", output) == 0
    out, err = capsys.readouterr()
    assert not out
    assert "--operation-field" in err
    assert json.loads(output.read_bytes())["variants"] == []
    with pytest.raises(RecordingError, match="already exists"):
        record("inspect", path, "--output", path)
    assert path.read_text() == '{"type":"L","action":"submit"}'
