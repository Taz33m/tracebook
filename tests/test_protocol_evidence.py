"""Exercise both endpoints with real NDJSON frames, including empty traces."""

import io
import json
import sys

import pytest

from tracebook.conformance import (
    AdapterProtocolError,
    ConformanceConfig,
    ExternalProcessAdapter,
    ReferenceEngineAdapter,
    serve_stdio,
)

HELLO = '{"type":"hello","protocol":"tracebook.conformance","protocol_version":1}'
READY = (
    '{"type":"ready","protocol":"tracebook.conformance","protocol_version":1,'
    '"engine":{"name":"case","version":"1","language":"Python"}}'
)
SNAPSHOT = '{"type":"snapshot","index":0,"state":{"books":[]}}'
COMPLETE = '{"type":"complete","event_count":0}'


def peer(*lines, after="", timeout=2):
    script = (
        "import sys\n"
        + "".join(f"sys.stdin.readline()\nprint({line!r},flush=True)\n" for line in lines)
        + after
    )
    return ExternalProcessAdapter(
        [sys.executable, "-c", script], ConformanceConfig(), timeout_seconds=timeout
    )


@pytest.mark.parametrize(
    "frame",
    [
        HELLO.replace(":1}", ":true}"),
        HELLO.replace(":1}", ":1.0}"),
        HELLO[:-1] + ',"config":{"tick_size":1,"tick_size":2}}',
        HELLO[:-1] + ',"config":{"tick_size":true}}',
        HELLO[:-1] + ',"extra":NaN}',
        HELLO[:-1] + ',"extra":1e999}',
        HELLO + '\n{"type":"snapshot","index":false}',
        HELLO + '\n{"type":"finish","event_count":0.0}',
    ],
)
def test_ambiguous_input_is_rejected_at_the_server(frame):
    sink = io.StringIO()
    # Include a legal finish so an accepted malformed frame cannot pass via EOF.
    assert (
        serve_stdio(
            ReferenceEngineAdapter,
            io.StringIO(frame + '\n{"type":"finish","event_count":0}\n'),
            sink,
        )
        == 2
    )
    assert json.loads(sink.getvalue().splitlines()[-1])["code"] == "PROTOCOL_ERROR"


@pytest.mark.parametrize(
    "line",
    [
        READY.replace(":1,", ":true,"),
        READY.replace(":1,", ":1.0,"),
        READY.replace('"name":', '"name":"wrong","name":'),
        READY[:-1] + ',"ignored":Infinity}',
    ],
)
def test_ambiguous_candidate_metadata_is_not_accepted(line):
    with pytest.raises(AdapterProtocolError):
        peer(line)


def test_boolean_and_float_cannot_confirm_empty_trace():
    candidate = peer(READY, SNAPSHOT.replace(":0,", ":false,"))
    with pytest.raises(AdapterProtocolError, match="snapshot"):
        candidate.snapshot()
    candidate.close()
    candidate = peer(READY, COMPLETE.replace(":0}", ":0.0}"))
    with pytest.raises(AdapterProtocolError, match="event_count"):
        candidate.close()


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"state": {}},
        {"state": {"books": [{"symbol": "X", "asks": []}]}},
        {"state": {"books": [{"symbol": "X", "bids": []}]}},
    ],
)
def test_snapshot_must_distinguish_empty_queues_from_missing_evidence(state):
    candidate = peer(READY, json.dumps({"type": "snapshot", "index": 0, **state}))
    with pytest.raises(AdapterProtocolError, match="snapshot"):
        candidate.snapshot()
    candidate.close()


def test_empty_book_is_valid_when_explicit():
    candidate = peer(READY, SNAPSHOT, COMPLETE)
    assert candidate.snapshot().books == ()
    candidate.close()


def test_missing_trades_must_not_count_as_no_fills():
    from tracebook.events import MarketEvent

    candidate = peer(
        READY,
        json.dumps(
            dict(
                type="observation",
                index=1,
                outcome=dict(status="applied"),
                state_hash="0" * 64,
                resting_order_count=0,
            )
        ),
    )
    with pytest.raises(AdapterProtocolError, match="trades"):
        candidate.apply(MarketEvent.from_mapping(dict(op="clear", symbol="X")), 1)
    candidate.close()


def test_clean_finish_signals_eof_before_waiting():
    candidate = peer(READY, COMPLETE, after="assert not sys.stdin.read()", timeout=1)
    candidate.close()
    candidate.close()


@pytest.mark.parametrize("count", [1, 5000])
def test_trailing_stdout_is_an_error_and_never_strands_the_reader(count):
    candidate = peer(READY, COMPLETE, after=f"print('extra\\n'*{count}, flush=True)")
    with pytest.raises(AdapterProtocolError, match="stdout"):
        candidate.close()
    assert not candidate._stdout_thread.is_alive()


def test_non_utf8_frames_fail_without_killing_the_diagnostics_reader():
    candidate = peer(READY, after="sys.stdin.readline()\nsys.stdout.buffer.write(bytes([255,10]))")
    with pytest.raises(AdapterProtocolError, match="UTF-8"):
        candidate.snapshot()
    candidate.close()
    peer(READY, COMPLETE, after="sys.stderr.buffer.write(bytes([255,10]))").close()


@pytest.mark.parametrize("held", ["stdout", "stderr"])
def test_descendant_cannot_strand_pipe_readers(held):
    other = "stdout" if held == "stderr" else "stderr"
    child = (
        "import subprocess\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1)'], "
        f"{other}=subprocess.DEVNULL)"
    )
    candidate = peer(READY, COMPLETE, after=child)
    candidate.timeout_seconds = 0.25
    with pytest.raises(AdapterProtocolError, match="timed out"):
        candidate.close()
    assert not candidate._stdout_thread.is_alive()
    assert not candidate._stderr_thread.is_alive()
    assert candidate._process.stdout.closed and candidate._process.stderr.closed


def test_delayed_eof_within_exit_budget_is_clean():
    child = (
        "import subprocess\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.35)'], "
        "stderr=subprocess.DEVNULL)"
    )
    candidate = peer(READY, COMPLETE, after=child)
    candidate.close()
    assert candidate._process.stdout.closed


@pytest.mark.parametrize("terminator", [b"", b"\n"])
def test_stdout_limit_counts_bytes_across_reads(monkeypatch, terminator):
    from tracebook.conformance import _pipes

    monkeypatch.setattr(_pipes, "MAX_FRAME_BYTES", 65536)
    script = (
        "sys.stdin.readline()\n"
        f"sys.stdout.buffer.write('é'.encode()*32769 + {terminator!r})\n"
        "sys.stdout.flush()\n"
    )
    candidate = peer(READY, after=script)
    try:
        with pytest.raises(AdapterProtocolError, match="stdout frame exceeds 65536 bytes"):
            candidate.snapshot()
    finally:
        candidate.close()


def test_stdout_limit_excludes_delimiter_and_does_not_restrict_stderr(monkeypatch):
    from tracebook.conformance import _pipes

    monkeypatch.setattr(_pipes, "MAX_FRAME_BYTES", 256)
    candidate = peer(READY.ljust(256), COMPLETE, after="sys.stderr.write('x'*70000+'end')")
    candidate.close()
    assert candidate._stderr_tail().endswith("end")
