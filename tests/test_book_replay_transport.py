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
