"""An optional byte pin covers source ID spellings absent from normalized replay hashes."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from tracebook.conformance.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recording/ids"


class _Pipe(BytesIO):
    def read(self, *args):
        raise AssertionError("must not buffer the whole recording")

    def seek(self, *args):
        raise AssertionError("must not rewind the recording")


@pytest.mark.parametrize("kind", ["jsonl", "csv", "csv-semicolon"])
def test_optional_source_digest_reads_exact_pipe_bytes_once_before_decoding(
    kind, monkeypatch, capsysbinary
):
    file = EXAMPLE / ("commands.jsonl" if kind == "jsonl" else "commands.csv")
    data = file.read_bytes().replace(b"\n", b"\r\n")
    if kind == "csv-semicolon":
        data = data.replace(b",", b";")
    data = b"\xef\xbb\xbf" + data + b"\r\n"
    args = [
        "record",
        "check",
        "-",
        "--input-format",
        kind,
        "--mapping",
        str(EXAMPLE / "reviewed.json"),
        "--expected",
        str(EXAMPLE / "expected.jsonl"),
    ]

    def run(payload, *options):
        pipe = _Pipe(payload)
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=pipe))
        assert main([*args, *options]) == 0
        assert not pipe.closed and pipe.tell() == len(payload)
        result = capsysbinary.readouterr().out
        assert b"Desk-" not in result
        return json.loads(result)

    baseline = run(data)
    assert "source_sha256" not in baseline
    for payload in [data, data.replace(b"Desk-A", b"Desk-C")]:
        result = run(payload, "--include-source-digest")
        assert result.pop("source_sha256") == "sha256:" + hashlib.sha256(payload).hexdigest()
        assert result == baseline
