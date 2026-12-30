"""Exercise the external book-replay client against scripted stdio peers."""

import json
import sys

import pytest

from tracebook.book_replay import (
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    BookReplayConfig,
    BookReplayEvent,
    BookReplayProtocolError,
    ExternalBookReplayAdapter,
    run_book_replay,
)

_READY = {
    "type": "ready",
    "protocol": PROTOCOL_NAME,
    "protocol_version": PROTOCOL_VERSION,
    "engine": {"name": "scripted", "version": "1", "language": "Python"},
}
_SNAPSHOT = {"type": "snapshot", "index": 0, "state": {"books": []}}
_COMPLETE = {"type": "complete", "event_count": 0}


def _peer(*responses, epilogue=""):
    script = """
import json
import sys
for response in json.loads(sys.argv[1]):
    if not sys.stdin.readline():
        sys.exit(2)
    print(json.dumps(response), flush=True)
""" + epilogue
    return ExternalBookReplayAdapter(
        [sys.executable, "-I", "-u", "-c", script, json.dumps(responses)],
        BookReplayConfig(),
    )


@pytest.mark.parametrize("version", [True, 1.0])
def test_version_must_be_an_integer_even_when_equal(version):
    with pytest.raises(BookReplayProtocolError, match="integer protocol_version"):
        _peer(dict(_READY, protocol_version=version))


@pytest.mark.parametrize(
    "response,expected",
    [
        (dict(_SNAPSHOT, index=False), "integer index"),
        (dict(_SNAPSHOT, index=0.0), "integer index"),
        ({"type": "snapshot", "index": 0}, "books array"),
        (dict(_SNAPSHOT, state={}), "books array"),
        (dict(_SNAPSHOT, state={"books": [None]}), "book snapshot must be an object"),
    ],
)
def test_invalid_snapshot_cannot_pass_an_empty_replay(response, expected):
    report = run_book_replay([], lambda config: _peer(_READY, response))
    assert report.operational_failure
    assert expected in report.divergence.message
    assert report.divergence.close_error is None


@pytest.mark.parametrize("count", [False, 0.0])
def test_completion_requires_integer_event_count(count):
    adapter = _peer(_READY, dict(_COMPLETE, event_count=count))
    with pytest.raises(BookReplayProtocolError, match="integer event_count"):
        adapter.close()


def test_invalid_observation_ends_the_exchange_without_a_secondary_finish_error():
    adapter = _peer(_READY, {"type": "observation", "index": 1, "outcome": {"status": []}})
    try:
        with pytest.raises(
            BookReplayProtocolError, match="invalid candidate observation at event 1"
        ):
            adapter.apply(BookReplayEvent("delete", "TEST", 1), 1)
    finally:
        adapter.close()
    assert adapter._process.returncode == 0


def test_shutdown_closes_input_before_waiting_for_peer_exit():
    adapter = _peer(_READY, _COMPLETE, epilogue="sys.stdin.read()")
    adapter.timeout_seconds = 1
    adapter.close()
    assert adapter._process.returncode == 0


@pytest.mark.parametrize("lines", [1, 10000])
def test_trailing_frames_fail_completion_without_blocking_the_reader(lines):
    adapter = _peer(_READY, _COMPLETE, epilogue=f"print('extra\\n' * {lines})")
    expected = "unexpected candidate output after complete" if lines == 1 else "stdout frame limit"
    with pytest.raises(BookReplayProtocolError, match=expected):
        adapter.close()
    assert adapter._process.returncode == 0
    assert not adapter._stdout_thread.is_alive()
    assert not adapter._stderr_thread.is_alive()


def test_non_utf8_stderr_is_diagnostic_only():
    adapter = _peer(_READY, _COMPLETE, epilogue=r"sys.stderr.buffer.write(b'log: \xff\n')")
    adapter.close()
    assert "log: \ufffd" in adapter._stderr_tail()


def test_non_utf8_stdout_is_a_protocol_failure():
    with pytest.raises(BookReplayProtocolError, match="UTF-8 stdout"):
        _peer(epilogue=r"sys.stdin.readline(); sys.stdout.buffer.write(b'\xff\n')")


@pytest.mark.parametrize("overflow_before_receive", [True, False])
def test_stdout_frame_limit_rejects_even_valid_queued_snapshots(
    monkeypatch, overflow_before_receive
):
    frame = json.dumps(_SNAPSHOT) + "\n"
    adapter = _peer(
        _READY, epilogue=f"sys.stdin.readline(); print({frame!r} * 1000); sys.stdin.read()"
    )
    try:
        adapter._send({"type": "snapshot", "index": 0})
        if overflow_before_receive:
            assert adapter._stdout_overflow.wait(5)
        else:
            # Simulate a reader filling the queue while _receive waits for a frame.
            get = adapter._stdout_queue.get

            def wait_for_burst(*args, **kwargs):
                assert adapter._stdout_overflow.wait(5)
                return get(*args, **kwargs)

            monkeypatch.setattr(adapter._stdout_queue, "get", wait_for_burst)
        with pytest.raises(BookReplayProtocolError, match="stdout frame limit"):
            adapter._receive("snapshot")
        if overflow_before_receive:
            assert adapter._stdout_queue.full()
    finally:
        adapter.close()
    assert adapter._process.returncode == 0
    assert not adapter._stdout_thread.is_alive()


@pytest.mark.parametrize(
    "bad_frame,reason",
    [
        ('{"type":"snapshot","index":0,"index":1}', "duplicate JSON key"),
        ('{"type":"snapshot","index":NaN}', "non-finite JSON number"),
        ('{"type":"snapshot"', "invalid JSON"),
    ],
)
def test_malformed_stdout_is_reported_once_and_peer_is_reaped(bad_frame, reason):
    adapter = _peer(
        _READY, epilogue=f"sys.stdin.readline(); print({bad_frame!r}); sys.stdin.read()"
    )
    try:
        with pytest.raises(BookReplayProtocolError, match=reason):
            adapter.snapshot()
    finally:
        adapter.close()
    assert adapter._process.returncode == 0


def test_book_peer_cannot_leave_stderr_open_in_a_child():
    child = (
        "import subprocess\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1)'], "
        "stdout=subprocess.DEVNULL)"
    )
    adapter = _peer(_READY, _COMPLETE, epilogue=child)
    adapter.timeout_seconds = 0.25
    with pytest.raises(BookReplayProtocolError, match="timed out"):
        adapter.close()
    assert not adapter._stderr_thread.is_alive()
    assert adapter._process.stderr.closed


def test_book_stdout_rejects_oversized_unterminated_frame(monkeypatch):
    from tracebook.conformance import _pipes

    monkeypatch.setattr(_pipes, "MAX_FRAME_BYTES", 256)
    with pytest.raises(BookReplayProtocolError, match="stdout frame exceeds 256 bytes"):
        _peer(epilogue="sys.stdin.readline(); sys.stdout.write('x'*257)")
