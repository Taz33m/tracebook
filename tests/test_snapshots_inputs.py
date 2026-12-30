"""An index and a book do not identify the commands that produced them."""

import hashlib

from tracebook.conformance.model import trace_sha256
from tracebook.events import MarketEvent
from tracebook.snapshots.series_inputs import EventPrefix


def test_incremental_prefix_interoperates_with_the_canonical_jsonl_format():
    first = MarketEvent.from_mapping(
        dict(op="submit", symbol="TEST", order_id=11, owner=1, side="sell", quantity=1, price=100)
    )
    line = (
        b'{"op":"new","order_id":11,"order_type":"LIMIT","owner":1,"price":100.0,'
        b'"quantity":1.0,"side":"SELL","symbol":"TEST","timestamp_ns":null}\n'
    )
    prefix = EventPrefix()
    assert prefix.count == 0
    assert prefix.sha256 == "sha256:" + hashlib.sha256(b"").hexdigest()
    prefix.append(first)
    assert prefix.sha256 == "sha256:" + hashlib.sha256(line).hexdigest()
    assert (
        prefix.sha256 == "sha256:f77e586461df547cbf08c06c77747ddebe5a103dfd794a602441da4f49a1dddc"
    )
    prefix.append(first)
    assert prefix.sha256 == "sha256:" + hashlib.sha256(line * 2).hexdigest()
    prefix.append(MarketEvent("clear", "München", timestamp_ns=2**53 + 1))
    assert prefix.count == 3
    events = [first, first, MarketEvent("clear", "München", timestamp_ns=2**53 + 1)]
    assert prefix.sha256 == trace_sha256(events)
    assert prefix.sha256 != trace_sha256(events[::-1])


def _line(index, digest, *, protocol=False):
    import json

    frame = {"type": "snapshot", "state": {"books": []}} if protocol else {"book": []}
    return json.dumps({**frame, "index": index, "input_sha256": digest})


def test_declared_digest_is_top_level_metadata_for_both_envelopes():
    from tracebook.snapshots.series import read_frames
    from tracebook.snapshots.series_inputs import DeclaredSnapshot

    for protocol in (True, False):
        digest = trace_sha256([MarketEvent("clear", "X")])
        (frame,) = read_frames(
            [_line(1, digest, protocol=protocol)], source="pipe", input_digests=True
        )
        assert isinstance(frame, DeclaredSnapshot)
        assert frame.checkpoint == 1 and frame.input_sha256 == digest


def test_late_bad_digest_keeps_the_original_source_position_and_does_not_echo_values():
    import pytest
    from tracebook.snapshots.series import read_frames

    for invalid in (
        None,
        True,
        1,
        [],
        {},
        "private",
        "a" * 64,
        "sha256:" + "F" * 64,
        "sha256:" + "a" * 63,
        "sha256:" + "a" * 65,
        "sha256:" + "a" * 64 + "\n",
    ):
        stream = read_frames(
            [_line(0, trace_sha256([])), _line(1, invalid)], source="actual", input_digests=True
        )
        assert next(stream).checkpoint == 0
        with pytest.raises(ValueError, match="actual: line 2: input_sha256") as err:
            next(stream)
        assert "private" not in str(err.value)


def test_declared_prefix_preserves_strict_frame_envelopes_and_initial_digest():
    import pytest
    from tracebook.snapshots.series import read_frames

    empty = trace_sha256([])
    digest = trace_sha256([MarketEvent("clear", "X")])
    for line, message in [
        (_line(0, digest), "empty prefix"),
        (_line(1, empty), "empty prefix"),
        (_line(1, digest)[:-1] + ',"extra":1}', "exactly index and book"),
        (_line(1, digest, protocol=True)[:-1] + ',"extra":1}', "exactly type, index and state"),
        (_line(1, digest)[:-1] + ',"input_sha256":null}', "duplicate field"),
        ('{"index":1,"book":{"input_sha256":"nested"}}', "missing input_sha256"),
    ]:
        with pytest.raises(ValueError, match=message):
            list(read_frames([line], source="pipe", input_digests=True))
    with pytest.raises(ValueError, match="--input-digests"):
        list(read_frames([_line(1, digest)], source="pipe"))
