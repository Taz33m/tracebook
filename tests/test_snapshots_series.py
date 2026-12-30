import json

import pytest

from tracebook.snapshots.columns import projection
from tracebook.snapshots.numbers import display
from tracebook.snapshots.series import compare_frames, read_frames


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


def _series(values):
    return read_frames(
        (_frame(i, {"symbol": "X", "bids": [[1, q]], "asks": []}) for i, q in values),
        source="dump",
    )


def test_first_observed_change_survives_a_later_match_and_a_second_difference():
    expected = _series([(2, 2), (5, 2), (6, 2), (7, 2), (9, 2)])
    actual = _series([(2, 2), (5, 3), (6, 4), (7, 2), (9, 3)])
    report = compare_frames(expected, actual)
    assert report["checkpoints"] == 5 and report["different_checkpoints"] == 3
    assert not report["matches"] and not report["last_matches"]
    first = report["first_difference"]
    assert first["position"] == 2 and first["index"] == 5
    assert first["previous_match"] == 2 and first["next_match"] == 7
    assert first["report"]["differences"][0]["actual"]["quantity"] == "3"


@pytest.mark.parametrize(
    "left,right,diagnostic",
    [
        ([(1, 1)], [(1, 2), (3, 1)], "expected stream ended"),
        ([(1, 1), (2, 1)], [(1, 2)], "actual stream ended"),
        ([(1, 1), (3, 1)], [(1, 2), (2, 2)], "expected event index 3, actual 2"),
    ],
)
def test_incomplete_alignment_after_a_real_difference_is_an_input_error(left, right, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        compare_frames(_series(left), _series(right))


def test_read_in_lockstep_without_materializing_either_series():
    reads = [0, 0]

    def events(side):
        for frame in _series((i, 1) for i in range(1, 501)):
            reads[side] += 1
            assert abs(reads[0] - reads[1]) <= 1
            yield frame

    report = compare_frames(events(0), events(1))
    assert report["matches"] and report["first_difference"] is None
    assert reads == [500, 500]


@pytest.mark.parametrize(
    "indexes,events,skipped,longest",
    [
        ([0], 0, 0, 0),
        ([1, 2, 3], 3, 0, 0),
        ([0, 1, 2, 3], 3, 0, 0),
        ([0, 4, 8, 9], 3, 6, 3),
        ([4, 5, 9, 10], 4, 6, 3),
        ([1000000000000], 1, 999999999999, 999999999999),
    ],
)
def test_bound_sampling_to_the_supplied_prefix(indexes, events, skipped, longest):
    data = [(i, 1) for i in indexes]
    report = compare_frames(_series(data), _series(data))
    assert report["sampling"] == {
        "first_index": indexes[0],
        "initial_included": indexes[0] == 0,
        "sampled_events": events,
        "skipped_events": skipped,
        "largest_skip": longest,
    }
    assert report["last_index"] == indexes[-1]
    assert report["checkpoints"] == len(indexes)
    assert ("initial_state" in report["unchecked"]) == (indexes[0] != 0)
    assert ("unsampled_events" in report["unchecked"]) == (skipped > 0)
    assert {"fills", "outcomes", "input_trace", "after_last_checkpoint"} <= set(report["unchecked"])


def test_count_order_evidence_only_on_comparable_checkpoints():
    book: dict = {"symbol": "X", "bids": [], "asks": []}
    frames = [_frame(0, book)]
    for i in range(1, 4):
        book["bids"].append({"price": 2 if i < 3 else 1, "quantity": 4, "order_id": i, "owner": i})
        frames.append(_frame(i, book))
    frames.append(_frame(4, book))

    def stream():
        return read_frames(frames, source="test")

    result = compare_frames(stream(), stream(), levels_per_side=1)
    assert result["checked_checkpoints"] == dict(depth=5, orders=4, priority=3, owners=4)
    assert result["order_coverage"] == dict(
        expected=7, actual=7, shared_at_level=7, shared_priority_queues=3, owners_compared=7
    )
    assert result["scope"] == dict(
        levels_per_side=1, expected_omitted_levels=2, actual_omitted_levels=2
    )
    assert "deeper_levels" in result["unchecked"]
    depth = compare_frames(stream(), stream(), depth_only=True)
    assert depth["checked_checkpoints"] == dict(depth=5, orders=0, priority=0, owners=0)
    assert {"orders", "priority", "owners"} <= set(depth["unchecked"])
    assert "scope" not in depth and "order_coverage" not in depth


@pytest.mark.parametrize("remove", ["owner", "order_id"])
@pytest.mark.parametrize("reverse", [True, False])
def test_empty_book_does_not_reset_projected_order_detail(remove, reverse):
    row = dict(symbol="X", side="sell", price=10, quantity=2, order_id=1)
    if remove == "owner":
        row["owner"] = 11
    reduced = {k: v for k, v in row.items() if k != remove}
    left, right = (row, reduced) if reverse else (reduced, row)
    lines = [_frame(1, [left]), _frame(2, []), _frame(3, [right])]
    with pytest.raises(ValueError, match=f"dump: line 3: {remove} must appear"):
        list(read_frames(lines, source="dump"))


def test_empty_books_and_side_changes_preserve_one_order_shape():
    row = dict(symbol="X", side="sell", price=10, quantity=2, order_id=1)
    books = [[], [row], [], [dict(row, side="buy", order_id=2)], []]
    lines = [_frame(i, rows) for i, rows in enumerate(books)]
    assert [s.has_ids for s in read_frames(lines, source="dump")] == [None, True, None, True, None]
