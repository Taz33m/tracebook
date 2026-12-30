"""End-to-end input declaration, independent replay and report coverage."""

import io
import json
import sys

from tracebook.conformance.cli import main
from tracebook.conformance.model import trace_sha256
from tracebook.events import load_market_events


def _events(path):
    path.write_bytes(
        b'{"op":"new","symbol":"TEST","order_id":11,"owner":1,'
        b'"side":"SELL","price":100,"quantity":1}\n'
        b'{"op":"cancel","symbol":"TEST","order_id":11}\n'
        b'{"op":"clear","symbol":"TEST"}\n'
    )
    return path


def _frames(trace, capsys, *options, declared=True):
    args = ["snapshot", str(trace), "--emit", "frames", *options]
    if declared:
        args.append("--input-digests")
    assert main(args) == 0
    return capsys.readouterr().out


def test_matching_declarations_do_not_claim_knowledge_of_the_input_trace(tmp_path, capsys):
    trace = _events(tmp_path / "events.jsonl")
    path = tmp_path / "frames.jsonl"
    path.write_text(_frames(trace, capsys, "--initial"))
    args = ["diff", "--frames", str(path), str(path), "--input-digests"]
    assert main(args) == 0
    result = capsys.readouterr()
    digest = trace_sha256(load_market_events(trace))
    assert digest in result.out and "No trace was rehashed" in result.out
    assert "Unchecked  input_trace" in result.out
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_digests"] == dict(
        mode="declared", checkpoints=4, last_sha256=digest, hashed_events=0
    )
    path.write_text(_frames(trace, capsys, "--initial", declared=False))
    assert main([*args[:-1], "--json"]) == 0
    del report["input_digests"]
    assert report == json.loads(capsys.readouterr().out)


def test_identical_ending_books_and_indexes_can_hide_different_commands(
    tmp_path, capsys, monkeypatch
):
    first = _events(tmp_path / "a.jsonl")
    second = tmp_path / "b.jsonl"
    second.write_text(first.read_text().replace('"quantity":1', '"quantity":2'))
    actual = tmp_path / "actual.jsonl"
    args = ["diff", "--frames", "--expect-last", "3", "-", str(actual)]
    for enabled in (False, True):
        original = _frames(first, capsys, "--every", "3", declared=enabled)
        changed = _frames(second, capsys, "--every", "3", declared=enabled)
        assert json.loads(original)["state"] == json.loads(changed)["state"]
        actual.write_text(changed)
        pipe = io.StringIO(original)
        monkeypatch.setattr(sys, "stdin", pipe)
        assert main(args + (["--input-digests"] if enabled else [])) == (2 if enabled else 0)
        result = capsys.readouterr()
        assert not pipe.closed
        if enabled:
            assert (
                not result.out
                and "checkpoint 3" in result.err
                and "input_sha256 differ" in result.err
            )
        else:
            assert "Match across 1 checkpoint" in result.out


def test_mixed_or_incomplete_declarations_never_fall_back_to_plain_comparison(tmp_path, capsys):
    trace = _events(tmp_path / "events.jsonl")
    expected, actual = tmp_path / "a", tmp_path / "b"
    text = _frames(trace, capsys)
    expected.write_text(text)
    rows = text.splitlines()
    last = json.loads(rows[-1])
    del last["input_sha256"]
    actual.write_text("\n".join(rows[:-1] + [json.dumps(last)]))
    args = ["diff", "--frames", str(expected), str(actual)]
    assert main([*args, "--input-digests", "--json"]) == 2
    out, err = capsys.readouterr()
    assert not out and "b: line 3: missing input_sha256" in err
    assert main(args) == 2
    assert "--input-digests" in capsys.readouterr().err
    assert main(["diff", str(expected), str(actual), "--input-digests"]) == 2
    assert "--input-digests requires --frames" in capsys.readouterr().err
