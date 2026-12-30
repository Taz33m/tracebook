import json

import pytest

from tracebook.snapshots.columns import projection
from tracebook.snapshots.numbers import display
from tracebook.snapshots.series import read_frames


def _frame(index, book=None):
    if book is None:
        return json.dumps(dict(type="snapshot", index=index, state={"books": []}))
    return json.dumps(dict(index=index, book=book))


def test_stream_protocol_and_native_envelopes_with_exact_values():
    raw = b'\xef\xbb\xbf{"type":"snapshot","index":0,"state":{"books":[]}}\r\n'
    frames = read_frames([raw, _frame(7)], source="pipe")
    assert [f.checkpoint for f in frames] == [0, 7]
    order = '{"px":0.1234567890123456789,"side":"B","quantity":2}'
    rows = ['{"index":7,"book":[' + order + "]}"]
    fields = projection({"fields": {"price": "px"}, "side_values": {"B": "bid", "S": "ask"}})
    (native,) = read_frames(rows, source="pipe", symbol="X", mapping=fields)
    assert native.checkpoint == 7
    assert display(next(iter(native.levels))[2]) == "0.1234567890123456789"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "  \r\n",
        b"\xff",
        "{}",
        "null",
        "[1]",
        _frame(2) + _frame(3),
        _frame(0),
        _frame(1),
        _frame(None),
        _frame(False),
        _frame(1.5),
        '{"index":2,"index":3,"book":[]}',
        '{"index":2,"book":[],"extra":false}',
        '{"index":2,"book":{"asks":[],"bids":[],"symbol":"X","symbol":"Y"}}',
        '{"type":"snapshot","index":2,"state":{},"book":[]}',
        _frame(2, {"symbol": "X", "bids": [], "asks": []}),
        _frame(2, json.loads(_frame(2))),
    ],
)
def test_reject_malformed_late_frames_with_source_location(bad):
    it = read_frames([_frame(1), bad], source="candidate.jsonl")
    assert next(it).checkpoint == 1
    with pytest.raises(ValueError, match=r"candidate.jsonl: line 2:"):
        next(it)


@pytest.mark.parametrize("idx", [True, -1, 1.0, "1", None])
def test_native_counters_are_exact_integers(idx):
    with pytest.raises(ValueError, match="index"):
        list(read_frames([_frame(idx, [])], source="file"))


def test_empty_export_cannot_become_a_pass():
    with pytest.raises(ValueError, match="at least one checkpoint"):
        list(read_frames([], source="file"))
