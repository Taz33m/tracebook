import pytest

from tracebook.snapshots.compare import compare
from tracebook.snapshots.read import parse_json


def test_read_decimal_pairs_without_binary_conversion():
    data = '{"symbol":"X","asks":[[0.1234567890123456789, 2]], "bids":[]}'
    a = parse_json(data)
    b = parse_json(data.replace("789", "788"))
    assert compare(a, b)["differences"][1]["price"] == "0.1234567890123456789"


def test_read_native_remaining_quantity():
    snap = parse_json(
        '{"symbol":"X","asks":[],"bids":[' '{"price":"1","remaining_quantity":2,"order_id":"007"}]}'
    )
    assert snap.has_ids


@pytest.mark.parametrize(
    "bad,field",
    [
        ('{"symbol":"A","asks":[]}', "bids"),
        ('{"bids":[],"asks":[]}', "symbol"),
        ('{"symbol":"Z","asks":{},"bids":[]}', "asks"),
        ('{"symbol":"Z","asks":[[1]],"bids":[]}', "asks"),
        ('{"symbol":"Z","asks":[[1,NaN]],"bids":[]}', "NaN"),
        ('{"symbol":"X","asks":[],"bids":[],"bids":[]}', "duplicate"),
        ('{"symbol":"X","asks":[[1,2,3]],"bids":[]}', "asks"),
    ],
)
def test_no_fallback_to_an_empty_book(bad, field):
    with pytest.raises(ValueError, match=field):
        parse_json(bad)
