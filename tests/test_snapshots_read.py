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


def test_native_multibook_snapshots_keep_empty_symbol_coverage():
    empty = '{"symbol":"X","bids":[],"asks":[]}'
    full = '{"symbol":"Y","bids":[[2,3]],"asks":[]}'
    snapshot = parse_json('{"books":[' + empty + "," + full + "]}")
    report = compare(snapshot, parse_json(full))
    assert not report["matches"] and not report["differences"]
    assert report["missing_symbols"] == ["X"]
    assert compare(parse_json(empty), parse_json(empty))["matches"]
    with pytest.raises(ValueError, match="duplicate symbol"):
        parse_json('{"books":[' + empty + "," + empty + "]}")
    with pytest.raises(ValueError, match="symbol"):
        parse_json(empty.replace('"X"', "null"))


def test_flat_resting_orders_compare_to_nested_books():
    flat = parse_json('[{"symbol":"X","side":"sell","price":1,"quantity":2,"order_id":3}]')
    nested = parse_json(
        '{"symbol":"X","bids":[],"asks":[' '{"order_id":"3","price":1,"remaining_quantity":2}]}'
    )
    assert compare(flat, nested)["matches"]
    with pytest.raises(ValueError, match="inherit"):
        parse_json('{"symbol":"X","bids":[],"asks":[{"symbol":"Z","price":1,"quantity":2}]}')
    with pytest.raises(ValueError, match="side"):
        parse_json('[{"symbol":"XYZ","price":1,"quantity":2}]')


def test_owner_change_and_absence_have_separate_meanings():
    template = '[{"symbol":"X","side":"buy","price":2,"quantity":4,"order_id":8,"owner":3}]'
    a = parse_json(template)
    b = parse_json(template.replace('"owner":3', '"owner":5'))
    c = parse_json(template.replace(',"owner":3', ""))
    diff = compare(a, b)
    assert diff["differences"][0]["queue"]["reassigned"] == [
        dict(order_id="8", expected="3", actual="5")
    ]
    assert "owners" in diff["checked"]
    assert compare(a, c)["matches"] and "owners" in compare(a, c)["unchecked"]
    assert compare(a, b, depth_only=True)["matches"]


def test_unrelated_mapping_cannot_mask_ambiguous_quantity():
    from tracebook.snapshots.read import parse_csv

    rows = "symbol,side,px,quantity,remaining_qty\nX,bid,1,3,2"
    with pytest.raises(ValueError, match="map quantity"):
        parse_csv(rows, {"price": "px"})
    with pytest.raises(ValueError, match="map quantity"):
        parse_json(
            '{"symbol":"X","asks":[],"bids":[{"price":1,"quantity":3,"remaining_qty":2}]}'
        )
