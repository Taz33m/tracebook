"""Mapped order exports retain exact prices, sizes, symbols and queue order."""

import json

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._identifiers import IdentifierTable
from tracebook.recording._reconcile import _Numbering, _observed
from tracebook.snapshots.columns import Projection, projection
from tracebook.snapshots.numbers import display


@pytest.fixture
def numbering():
    ids = IdentifierTable()
    for identity in ("filled", "resting", "private-a", "private-b"):
        ids.number(identity)
    return _Numbering(8, {"order_id": ids})


def test_raw_csv_and_wrapped_orders_agree_after_exact_native_units(numbering):
    columns = dict(
        fields={"order_id": "client", "quantity": "remaining_qty"},
        price_unit="0.01",
        quantity_unit="0.001",
        side_values={"B": "bid", "S": "ask"},
    )
    csv = (
        "client,price,quantity,remaining_qty,side\n"
        "private-b,10101,2500,750,B\nprivate-a,10101,1500,1250,B\n"
    )
    data = {
        "Pair": "ABC",
        "Orders": [
            dict(client=client, price=10101, quantity=2500, remaining_qty=qty, side="B")
            for client, qty in [("private-b", 750), ("private-a", 1250)]
        ],
    }
    flat = _observed(csv, numbering, projection(columns), csv=True, symbol="ABC")
    wrapped = _observed(
        json.dumps(data), numbering, projection(dict(columns, rows="Orders", symbol_field="Pair"))
    )
    assert flat == wrapped
    [(key, queue)] = wrapped.levels.items()
    assert display(key[2]) == "101.01"
    assert [(row.order_id, display(row.quantity)) for row in queue] == [
        ("4", "0.75"),
        ("3", "1.25"),
    ]


def test_empty_exports_need_market_identity(numbering):
    with pytest.raises(RecordingError, match="--symbol"):
        _observed("[]", numbering, Projection())
    empty = _observed("[]", numbering, Projection(), symbol="X")
    assert empty.symbols == {"X"} and not empty.levels
    assert _observed('{"symbol":"X","bids":[],"asks":[]}', numbering, Projection()) == empty


@pytest.mark.parametrize(
    ("book", "message"),
    [
        ('{"symbol":"X","bids":[[2,3]],"asks":[]}', "order_id"),
        (
            '[{"order_id":"private-a","symbol":"X","side":"bid","price":2,"remaining_qty":2}]',
            "remaining quantity",
        ),
        (
            '[{"symbol":"X","side":"private","order_id":"private-a","price":2,"quantity":1}]',
            "invalid observed",
        ),
        ('[{"private":0,"private":1}]', "invalid observed"),
        (
            '[{"symbol":"X","side":"bid","order_id":"private-a","price":2,"quantity":1},'
            '{"symbol":"X","side":"ask","order_id":"private-a","price":4,"quantity":1}]',
            "duplicate observed",
        ),
    ],
)
def test_ambiguous_and_malformed_books_fail_without_echoing_private_values(
    book, message, numbering
):
    with pytest.raises(RecordingError, match=message) as exc:
        _observed(book, numbering, Projection())
    assert "private" not in str(exc.value)


def test_only_one_final_native_checkpoint_is_accepted(numbering):
    book = dict(symbol="X", bids=[], asks=[])
    observed = _observed(json.dumps({"index": 8, "book": book}), numbering, Projection())
    assert observed == _observed(json.dumps(book), numbering, Projection())
    for index in (0, 7, 9, True, 8.0, "8", None, -1):
        with pytest.raises(RecordingError, match="final event count 8"):
            _observed(json.dumps({"index": index, "book": book}), numbering, Projection())
    for data in [
        {**book, "index": 8},
        {"books": [{**book, "index": 8}]},
        {"index": 8, "book": {"index": 8, "book": book}},
        {"index": 8, "book": book, "extra": "private"},
        {"type": "snapshot", "index": 8, "state": {"books": [book]}},
    ]:
        with pytest.raises(RecordingError, match="index") as exc:
            _observed(json.dumps(data), numbering, Projection())
        assert "private" not in str(exc.value)


def test_row_index_cannot_bypass_checkpoint_validation(numbering):
    data = "index,symbol,side,order_id,price,quantity\n1,ABC,bid,resting,10,5\n"
    with pytest.raises(RecordingError, match="CSV index is ambiguous"):
        _observed(data, numbering, Projection(), csv=True)


def test_canonical_projection_retains_queues_empty_markets_and_exact_values(numbering):
    from tracebook.recording._reconcile import _document
    from tracebook.snapshots.read import parse_document

    def row(token, price):
        return dict(order_id=token, price=price, quantity="0.00000000000000001", owner=12)

    data = {
        "books": [
            dict(symbol="Y", bids=[], asks=[]),
            dict(
                symbol="X",
                bids=[row("resting", 3), row("private-b", 4), row("private-a", 4)],
                asks=[row("filled", "9007199254740993.125")],
            ),
        ]
    }
    source = _observed(json.dumps(data), numbering, Projection())
    result = _document(source)
    assert "private" not in json.dumps(result)
    book, empty = result["books"]
    assert empty == dict(symbol="Y", bids=[], asks=[])
    assert [r["order_id"] for r in book["bids"]] == [4, 3, 2]
    assert book["asks"] == [
        dict(
            order_id=1,
            owner=12,
            price="9007199254740993.125",
            remaining_quantity="0.00000000000000001",
        )
    ]
    assert parse_document(result, Projection()) == source


def test_unknown_ownership_stays_unchecked_in_diffs(numbering):
    from tracebook.recording._reconcile import _document

    data = '[{"symbol":"X","side":"bid","price":5,"quantity":2,"order_id":"resting"}]'
    result = _document(_observed(data, numbering, Projection()))
    assert result["books"][0]["bids"] == [dict(order_id=2, price="5", remaining_quantity="2")]
