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
