from contextlib import closing
from hashlib import sha256

from tracebook.conformance import ConformanceConfig
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.events import load_market_events
from tracebook.scaffold.checks import cases, extended_cases, extended_names, fixtures
from tracebook.scaffold.project import publish


def test_baseline_traces_remain_byte_identical_and_extensions_are_separate(tmp_path):
    baseline = fixtures()
    encoded = b"".join(n.encode() + b"\0" + b for n, b in baseline.items())
    assert (
        sha256(encoded).hexdigest()
        == "de1c2756481cf63db8bb218ee8e197152b6113c7c6cd3b24e91e1f72b9ac9ae7"
    )
    combined = fixtures(extended=True)
    assert baseline.items() <= combined.items()
    assert cases(extended=True) == cases() + extended_cases()
    assert extended_names() == tuple(c.name for c in extended_cases())
    paths = {f"checks/extended/{name}.jsonl" for name in extended_names()}
    assert combined.keys() - baseline.keys() == paths
    root = publish(tmp_path / "adapter", combined)
    for case in extended_cases():
        assert tuple(load_market_events(root / case.path)) == case.events


def _replay(name):
    case = next(c for c in extended_cases() if c.name == name)
    with closing(ReferenceEngineAdapter(ConformanceConfig())) as ref:
        return [(ref.apply(event, i), ref.snapshot()) for i, event in enumerate(case.events, 1)]


def test_new_traces_observe_exact_client_identity_and_source_order():
    (_, _), (last, book) = _replay("exact-id")
    (order,) = book.books[0].bids
    assert (order.order_id, order.owner, order.price, order.remaining_quantity) == (
        2**53 + 1,
        37,
        "37.75",
        "1",
    )
    assert last.trades[0].buy_order_id == order.order_id
    assert last.trades[0].quantity == "0.25"

    (_, _), (_, before), (last, _) = _replay("file-priority")
    assert [o.order_id for o in before.books[0].asks] == [41, 7]
    assert [(f.sell_order_id, f.quantity) for f in last.trades] == [(41, "2"), (7, "1")]


def test_sweep_reveals_a_hidden_level_or_a_reused_price():
    _, (_, before), (last, after) = _replay("level-sweep")
    assert [row.price for row in before.books[0].bids] == ["101", "99"]
    assert [(f.price, f.quantity) for f in last.trades] == [("101", "1"), ("99", "2")]
    (remainder,) = after.books[0].bids
    assert (remainder.order_id, remainder.remaining_quantity) == (1, "2")


def test_partial_reduce_preserves_priority_and_uses_actual_remaining_size():
    *_, (_, reduced), (last, _) = _replay("partial-reduce")
    assert [(r.order_id, r.remaining_quantity) for r in reduced.books[0].bids] == [
        (1, "2"),
        (2, "3"),
    ]
    assert [(f.buy_order_id, f.quantity) for f in last.trades] == [(1, "2"), (2, "1")]


def test_omitted_replacement_fields_come_from_the_live_order():
    _, (fill, _), (_, repriced) = _replay("partial-reprice")
    assert fill.trades[0].quantity == "2"
    (rest,) = repriced.books[0].asks
    assert (rest.order_id, rest.price, rest.remaining_quantity) == (1, "101", "4")
    *_, (_, queue), (trade, _) = _replay("smaller-replace")
    assert [(o.order_id, o.price, o.remaining_quantity) for o in queue.books[0].bids] == [
        (2, "100", "2"),
        (1, "100", "1"),
    ]
    assert trade.trades[0].buy_order_id == 2


def test_invalid_replacement_cannot_cancel_or_requeue_before_rejection():
    _, (_, before), (rejected, after) = _replay("invalid-replace")
    assert rejected.outcome.reason == "INVALID_REPLACEMENT"
    assert not rejected.trades and after == before


def test_duplicate_refusal_expires_only_when_the_active_order_retires():
    (_, before), (duplicate, after), (_, empty), (reuse, end) = _replay("duplicate-reuse")
    assert duplicate.outcome.reason == "DUPLICATE_ORDER_ID"
    assert not duplicate.trades and before == after
    assert len(empty.books) == 1 and empty.order_count == 0
    assert reuse.outcome.status == "applied" and end.books[0].asks[0].order_id == 1


def test_an_unknown_cancel_has_no_market_side_effect():
    ((rejected, after),) = _replay("absent-cancel")
    assert rejected.outcome.reason == "ORDER_NOT_ACTIVE" and not after.books


def test_clear_is_isolated_even_when_opposite_orders_share_one_source_id():
    _, (submission, both), (_, cleared) = _replay("market-clear")
    assert not submission.trades and both.order_count == 2
    a, b = both.books
    assert a.bids[0].order_id == b.asks[0].order_id == 1
    empty, untouched = cleared.books
    assert empty.symbol == "ALPHA" and not empty.bids and not empty.asks
    assert untouched == b and b.symbol == "BETA" and b.asks[0].owner == 22
