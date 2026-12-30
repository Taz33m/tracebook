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


def test_trace_and_source_pins_protect_different_inputs_in_one_pass():
    from tracebook.recording import RecordingError, check_recording
    from tracebook.recording._reconcile import _numbering

    data = (EXAMPLE / "commands.jsonl").read_bytes()
    mapping = json.loads((EXAMPLE / "reviewed.json").read_bytes())
    trace = check_recording(_Pipe(data), mapping)["trace_sha256"]
    raw = "sha256:" + hashlib.sha256(data).hexdigest()
    original = _numbering(_Pipe(data), mapping, expect_source=raw, expect_trace=trace)
    assert original.events == 10
    renamed = data.replace(b"Desk-A", b"unpublished-rename")
    assert _numbering(_Pipe(renamed), mapping, expect_trace=trace).events == 10
    with pytest.raises(RecordingError, match="source bytes differ") as exc:
        _numbering(_Pipe(renamed), mapping, expect_source=raw, expect_trace=trace)
    assert "unpublished" not in str(exc.value)
    mapping["variants"][0]["fields"]["quantity"] = {"path": "/qty", "scale": "2"}
    with pytest.raises(RecordingError, match="trace differs"):
        _numbering(_Pipe(data), mapping, expect_source=raw, expect_trace=trace)
    for invalid in ["", raw.upper(), raw[:-1], raw + "x"]:
        stream = _Pipe(data)
        with pytest.raises(RecordingError, match="--expect-source"):
            _numbering(stream, mapping, expect_source=invalid)
        assert stream.tell() == 0


def test_unpinned_trace_validates_every_command_without_building_jsonl(monkeypatch):
    from tracebook.recording import RecordingError, _reconcile

    data = (EXAMPLE / "commands.jsonl").read_bytes()
    mapping = json.loads((EXAMPLE / "reviewed.json").read_bytes())

    def unused(_):
        raise AssertionError("unpinned reconciliation has no consumer for replay JSONL")

    monkeypatch.setattr(_reconcile, "canonical_event_jsonl_line", unused)
    raw = "sha256:" + hashlib.sha256(data).hexdigest()
    assert _reconcile._numbering(_Pipe(data), mapping, expect_source=raw).events == 10
    with pytest.raises(RecordingError, match="line 11"):
        _reconcile._numbering(_Pipe(data + b'{"action":"BAD"}'), mapping)
