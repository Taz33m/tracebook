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


def _declared(*pairs, protocol=False):
    from tracebook.snapshots.series import read_frames

    return read_frames(
        (_line(index, digest, protocol=protocol) for index, digest in pairs),
        source="stream",
        input_digests=True,
    )


def test_pairwise_digest_agreement_only_checks_exporter_declarations():
    from tracebook.snapshots.series import compare_frames

    # Both exporters could claim an unrelated digest.
    pairs = [(0, trace_sha256([])), (7, "sha256:" + "f" * 64)]
    result = compare_frames(_declared(*pairs), _declared(*pairs, protocol=True), input_digests=True)
    assert result["matches"]
    assert result["input_digests"] == {
        "mode": "declared",
        "checkpoints": 2,
        "last_sha256": pairs[-1][1],
        "hashed_events": 0,
    }
    assert "input_trace" in result["unchecked"]
    assert "unsampled_events" in result["unchecked"]


def test_mismatched_declarations_invalidate_aligned_identical_books_even_in_depth_only_mode():
    import pytest
    from tracebook.snapshots.series import compare_frames

    first = (2, "sha256:" + "a" * 64)
    left = _declared(first, (4, "sha256:" + "b" * 64))
    right = _declared(first, (4, "sha256:" + "c" * 64))
    with pytest.raises(
        ValueError, match="event checkpoint 4: expected and actual input_sha256 differ"
    ):
        compare_frames(left, right, input_digests=True, depth_only=True)


def test_missing_unchecked_or_stale_declarations_are_not_silently_skipped():
    import pytest
    from tracebook.snapshots.series import compare_frames, read_frames

    digest = "sha256:" + "a" * 64
    plain = read_frames(['{"index":1,"book":[]}'], source="book")
    with pytest.raises(ValueError, match="both frames require input_sha256"):
        compare_frames(plain, _declared((1, digest)), input_digests=True)
    with pytest.raises(ValueError, match="enable input_digests"):
        compare_frames(_declared((1, digest)), _declared((1, digest)))
    pairs = [(1, digest), (4, digest)]
    with pytest.raises(ValueError, match="event checkpoint 4: repeated input_sha256"):
        compare_frames(_declared(*pairs), _declared(*pairs), input_digests=True)


def _events():
    return [MarketEvent("clear", "X", timestamp_ns=n) for n in range(5)]


def test_rehash_covers_unsampled_events_and_keeps_delivery_unchecked():
    from tracebook.snapshots.series import compare_frames

    events = _events()
    pairs = [(index, trace_sha256(events[:index])) for index in [0, 2, 5]]
    result = compare_frames(_declared(*pairs), _declared(*pairs), input_trace=iter(events))
    assert result["input_digests"] == dict(
        mode="rehashed",
        checkpoints=3,
        last_sha256=trace_sha256(events),
        hashed_events=5,
        trace_events=5,
    )
    assert result["sampling"]["skipped_events"] == 3
    assert "input_trace" not in result["unchecked"]
    assert {"engine_inputs", "unsampled_events", "after_last_checkpoint"} <= set(
        result["unchecked"]
    )


def test_rehash_catches_each_exporter_and_shared_mistakes_before_a_matching_final_digest():
    import pytest
    from tracebook.snapshots.series import compare_frames

    events = _events()
    accurate = (3, trace_sha256(events[:3]))
    wrong = (3, trace_sha256(events[:3][::-1]))
    last = (5, trace_sha256(events))
    for expected, actual, sides in [
        (accurate, wrong, "actual"),
        (wrong, accurate, "expected"),
        (wrong, wrong, "expected and actual"),
    ]:
        with pytest.raises(ValueError, match=f"checkpoint 3: {sides} input_sha256 .*--input-trace"):
            compare_frames(_declared(expected, last), _declared(actual, last), input_trace=events)


def test_only_an_explicit_matching_boundary_allows_a_longer_independent_trace():
    import pytest
    from tracebook.snapshots.series import compare_frames

    events = _events()
    for end in (0, 3):

        def stream():
            return _declared((end, trace_sha256(events[:end])))

        with pytest.raises(ValueError, match=f"continues after final checkpoint {end}"):
            compare_frames(stream(), stream(), input_trace=events)
        with pytest.raises(ValueError, match=f"--expect-last {end+1}"):
            compare_frames(stream(), stream(), input_trace=events, expect_last=end + 1)
        report = compare_frames(stream(), stream(), input_trace=events, expect_last=end)
        assert report["input_digests"] == {
            "mode": "rehashed",
            "checkpoints": 1,
            "last_sha256": trace_sha256(events[:end]),
            "hashed_events": end,
            "trace_events": len(events),
        }


def test_trace_exhaustion_distinguishes_empty_and_short_replays():
    import pytest
    from tracebook.snapshots.series import compare_frames

    initial = (0, trace_sha256([]))
    report = compare_frames(_declared(initial), _declared(initial), input_trace=[])
    assert report["input_digests"]["mode"] == "rehashed"
    assert report["input_digests"]["trace_events"] == 0
    index = 10**40
    pair = (index, "sha256:" + "f" * 64)
    with pytest.raises(ValueError, match=f"checkpoint {index}: --input-trace ended at event 5"):
        compare_frames(_declared(pair), _declared(pair), input_trace=_events(), expect_last=index)


def test_rehasher_advances_no_further_than_the_aligned_pair_before_comparison():
    from tracebook.snapshots.series import compare_frames

    inputs = [MarketEvent("clear", "X", timestamp_ns=i) for i in range(100)]
    sampled = [0, 1, 17, 99, 100]
    pairs = [(index, trace_sha256(inputs[:index])) for index in sampled]
    open_index = [0, 0]
    consumed = 0

    def series(side):
        for frame in _declared(*pairs):
            assert consumed == open_index[side]
            open_index[side] = frame.checkpoint
            yield frame
        assert consumed == 100

    def events():
        nonlocal consumed
        for event in inputs:
            consumed += 1
            assert min(open_index) >= consumed
            yield event

    result = compare_frames(series(0), series(1), input_trace=events())
    assert result["input_digests"]["hashed_events"] == consumed == 100
    assert result["input_digests"]["checkpoints"] == len(pairs)
