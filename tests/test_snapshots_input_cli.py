"""End-to-end input declaration, independent replay and report coverage."""

import io
import json
import sys

import pytest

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


def test_trace_rehashes_canonical_events_across_different_file_representations(tmp_path, capsys):
    trace = _events(tmp_path / "native.jsonl")
    independent = tmp_path / "independent.csv"
    independent.write_text(
        "symbol,op,order_id,side,price,quantity,owner\n"
        "TEST,submit,11,sell,100.00,1.000,1\nTEST,cancel,11,,,,-1\nTEST,clear,,,,,-1\n",
        encoding="utf-8-sig",
    )
    series = tmp_path / "frames"
    series.write_text(_frames(trace, capsys, "--initial", "--every", "2"))
    args = ["diff", "--frames", str(series), str(series), "--input-trace", str(independent)]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Rehashed 3 of 3 supplied events" in text
    assert "Engine delivery unverified" in text and "Unchecked  engine_inputs" in text
    assert main([*args, "--input-digests", "--json"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) not in out
    report = json.loads(out)
    assert report["input_digests"] == dict(
        mode="rehashed",
        checkpoints=3,
        last_sha256=trace_sha256(load_market_events(trace)),
        hashed_events=3,
        trace_events=3,
    )
    assert "engine_inputs" in report["unchecked"] and "unsampled_events" in report["unchecked"]


def test_both_exporters_claim_the_wrong_inputs_at_the_same_index(tmp_path, capsys):
    trace = _events(tmp_path / "events.jsonl")
    a, b = tmp_path / "a", tmp_path / "b"
    text = _frames(trace, capsys, "--every", "3")
    a.write_text(text)
    b.write_text(text)
    trace.write_text(trace.read_text().replace('"owner":1', '"owner":3'))
    args = ["diff", "--frames", str(a), str(b)]
    assert main([*args, "--input-digests"]) == 0
    capsys.readouterr()
    assert main([*args, "--input-trace", str(trace), "--json"]) == 2
    out, err = capsys.readouterr()
    assert not out and "checkpoint 3: expected and actual input_sha256" in err
    assert main(["diff", str(a), str(b), "--input-trace", str(trace)]) == 2
    assert "--input-trace requires --frames" in capsys.readouterr().err


def test_guard_rejects_a_trace_file_alias_even_through_stdin_or_a_hard_link(
    tmp_path, capsys, monkeypatch
):
    trace = _events(tmp_path / "trace.jsonl")
    path = tmp_path / "frames"
    path.write_text(_frames(trace, capsys))
    alias = tmp_path / "alias"
    alias.hardlink_to(trace)
    with trace.open() as redirected:
        monkeypatch.setattr(sys, "stdin", redirected)
        for frame in (trace, alias, "-"):
            args = ["diff", "--frames", str(frame), str(path), "--input-trace", str(trace)]
            assert main(args) == 2
            out, err = capsys.readouterr()
            assert not out and "separate from both frame streams" in err
        assert not redirected.closed and redirected.tell() == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO(path.read_text()))
    assert main(["diff", "--frames", str(path), "-", "--input-trace", str(trace)]) == 0


@pytest.mark.parametrize("flag", ["--input-digests", "--input-trace"])
def test_bad_final_prefix_invalidates_an_earlier_real_book_difference(tmp_path, capsys, flag):
    trace = _events(tmp_path / "events.jsonl")
    events = load_market_events(trace)
    a, b = tmp_path / "a", tmp_path / "b"

    def frame(index, count, quantity):
        return (
            json.dumps(
                dict(
                    index=index,
                    book=dict(symbol="TEST", bids=[[100, quantity]], asks=[]),
                    input_sha256=trace_sha256(events[:count]),
                )
            )
            + "\n"
        )

    a.write_text(frame(1, 1, 1) + frame(3, 3, 2))
    b.write_text(frame(1, 1, 2) + frame(3, 2, 2))
    args = ["diff", "--frames", str(a), str(b), "--json", flag]
    if flag == "--input-trace":
        args.append(str(trace))
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "event checkpoint 3" in err and "actual input_sha256" in err
    b.write_text(frame(1, 1, 2) + frame(3, 3, 2))
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["different_checkpoints"] == 1
    assert report["first_difference"]["index"] == 1 and report["last_matches"]


def test_shared_truncation_requires_explicit_cutoff_and_validates_the_remaining_input(
    tmp_path, capsys
):
    trace = _events(tmp_path / "events.jsonl")
    a, b = tmp_path / "a", tmp_path / "b"
    frames = _frames(trace, capsys, "--at", "2")
    a.write_text(frames)
    b.write_text(frames)
    args = ["diff", "--frames", str(a), str(b), "--input-trace", str(trace)]
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "--input-trace continues after final checkpoint 2" in err
    args += ["--expect-last", "2"]
    assert main(args) == 0
    assert "Rehashed 2 of 3 supplied events" in capsys.readouterr().out
    with trace.open("ab") as handle:
        handle.write(b'{"op":"private"}\n')
    assert main([*args, "--json"]) == 2
    out, err = capsys.readouterr()
    assert not out and "invalid normalized replay near event 4" in err and "private" not in err


@pytest.mark.parametrize(
    "bad_tail",
    [
        b'{"op":"clear","symbol":"TEST","symbol":"private"}\n',
        b'{"op":"private","x":' + b"[" * 5000,
        b'{"op":"private"}\n',
        b"\xff",
    ],
)
def test_bad_terminal_event_does_not_produce_a_report_or_echo_raw_input(bad_tail, tmp_path, capsys):
    trace = _events(tmp_path / "events.ndjson")
    frames = tmp_path / "frames"
    frames.write_text(_frames(trace, capsys))
    with trace.open("ab") as handle:
        handle.write(bad_tail)
    args = ["diff", "--frames", str(frames), str(frames), "--input-trace", str(trace), "--json"]
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "--input-trace: invalid normalized replay" in err
    assert "private" not in err


def test_rehashed_mismatch_identifies_a_sample_window_and_releases_all_three_files(
    tmp_path, capsys, monkeypatch
):
    from pathlib import Path

    original = _events(tmp_path / "events.jsonl")
    # Index 2 is the first mismatch, but the next sampled prefix ends at 3.
    reference = tmp_path / "reference"
    text = _frames(original, capsys)
    frames = text.splitlines()
    reference.write_text(frames[0] + "\n" + frames[2])
    candidate = tmp_path / "candidate"
    candidate.write_text(reference.read_text())
    changed = original.read_bytes().replace(b'"op":"cancel"', b'"op":"cancel","timestamp_ns":1')
    original.write_bytes(changed)
    handles = []
    open_path = Path.open

    def track(path, *args, **kwargs):
        handle = open_path(path, *args, **kwargs)
        if path in (original, reference, candidate):
            handles.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", track)
    assert (
        main(["diff", "--frames", str(reference), str(candidate), "--input-trace", str(original)])
        == 2
    )
    out, err = capsys.readouterr()
    assert not out and "event checkpoint 3" in err and "inspect events 2 through 3" in err
    assert len(handles) == 3 and all(handle.closed for handle in handles)


def test_invalid_trace_path_fails_before_waiting_on_frame_stdin(tmp_path, capsys, monkeypatch):
    stream = io.StringIO("unread")
    monkeypatch.setattr(sys, "stdin", stream)
    unsupported = tmp_path / "events.bin"
    unsupported.touch()
    for invalid in ("-", str(tmp_path), str(tmp_path / "missing.jsonl"), str(unsupported)):
        assert main(["diff", "--frames", "-", "other", "--input-trace", invalid]) == 2
        out, err = capsys.readouterr()
        assert not out and "--input-trace" in err
    assert stream.tell() == 0 and not stream.closed


def test_uncanonicalizable_input_names_the_event_without_echoing_the_symbol(tmp_path, capsys):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"op":"clear","symbol":"private\\ud800"}\n')
    assert main(["snapshot", str(path), "--emit", "frames", "--input-digests"]) == 2
    out, err = capsys.readouterr()
    assert not out and "input event 1" in err and "canonical UTF-8" in err
    assert "private" not in err
