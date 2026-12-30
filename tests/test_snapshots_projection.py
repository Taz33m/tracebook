import pytest

from tracebook.snapshots.columns import projection
from tracebook.snapshots.read import parse_csv, parse_json


@pytest.mark.parametrize(
    "config",
    [
        {"quantity": "size", "price_unit": "1"},
        {"fields": {}},
        {"fields": {"quantity": "order_id"}},
        {"price_unit": False},
        {"quantity_unit": None},
        {"quantity_unit": "0"},
        {"quantity_unit": "1e-65"},
        {"price_unit": []},
        {"price_unit": "1", "units": "usd"},
    ],
)
def test_invalid_export_maps(config):
    with pytest.raises(ValueError):
        projection(config)


def test_independent_price_and_quantity_units_work_for_csv_and_json_pairs():
    csv = parse_csv(
        "symbol,side,price,size\nX,BID,1100,3\n",
        {"fields": {"quantity": "size"}, "price_unit": "0.01", "quantity_unit": "0.5"},
    )
    pairs = parse_json(
        '{"symbol":"X","bids":[["44",15]],"asks":[]}',
        {"price_unit": "0.25", "quantity_unit": "0.1"},
    )
    assert pairs == csv == parse_json('{"symbol":"X","bids":[[11,1.5]],"asks":[]}')


def test_nested_level_mapping_selects_only_visible_depth():
    raw = """{"symbol":"X","bids":[{"price":25,"visible_quantity":400,
             "hidden_quantity":50,"order_count":2,"orders":[{},{}]}],"asks":[]}"""
    spec = {"fields": {"quantity": "visible_quantity"}, "quantity_unit": "0.01"}
    result = parse_json(raw, spec)
    assert result == parse_json('{"symbol":"X","bids":[[25,4]],"asks":[]}')
    assert result.has_ids is False and result.owners is False


@pytest.mark.parametrize(
    "row,fields,reason",
    [
        ("[1,2]", {"price": "p"}, "object rows"),
        ('{"p":1,"q":2,"symbol":"Y"}', {"price": "p", "quantity": "q"}, "inherit"),
        ('{"p":1,"q":2,"side":"SELL"}', {"price": "p", "quantity": "q"}, "inherit"),
        ('{"price":1,"quantity":2}', {"owner": "user_id"}, "missing source column"),
        ('{"price":1,"quantity":2}', {"side": "direction"}, "inherit"),
    ],
)
def test_nested_fields_must_be_applicable_and_cannot_override_the_book(row, fields, reason):
    with pytest.raises(ValueError, match=reason):
        parse_json('{"symbol":"X","bids":[' + row + '],"asks":[]}', fields)


@pytest.mark.parametrize(
    "data",
    [
        '{"symbol":"X","books":[]}',
        '{"symbol":"X","bids":[],"asks":[],"orders":[{"price":1,"quantity":2}]}',
        '{"symbol":"X","bids":[],"asks":[],"Orders":[]}',
        '{"books":[{"symbol":"X","bids":[],"asks":[],"books":[]}]}',
        '[{"symbol":"X","side":"bid","price":1,"quantity":2,"asks":[]}]',
        '{"symbol":"X","bids":[{"price":1,"quantity":2,"orders":[]}],"asks":[]}',
    ],
)
def test_mixed_representations_cannot_hide_a_second_book_or_queue(data):
    with pytest.raises(ValueError):
        parse_json(data)


def test_select_wrapped_rows_and_verify_market_at_both_levels():
    spec = {"rows": "Orders", "symbol_field": "Symbol"}
    rows = '{"Symbol":"X","Orders":[{"price":1,"quantity":2,"side":"BUY"}]}'
    assert parse_json(rows, spec) == parse_json('{"symbol":"X","bids":[[1,2]],"asks":[]}')
    with pytest.raises(ValueError, match="symbol"):
        parse_json(rows, spec, "Y")
    with pytest.raises(ValueError, match=r"Orders\[0\].*symbol"):
        parse_json(rows.replace('"price"', '"symbol":"Z","price"'), spec)
    with pytest.raises(ValueError, match="JSON object"):
        parse_csv("symbol,side,price,quantity\nX,bid,1,2", spec)


@pytest.mark.parametrize(
    "data, options",
    [
        ('{"Symbol":"X","Orders":[]}', {"rows": "Orders"}),
        ('{"Symbol":"X","Orders":[]}', {"rows": "Orders", "symbol_field": "Orders"}),
        ('{"Orders":[]}', {"rows": "Orders", "symbol_field": "Symbol"}),
        ('{"Orders":null}', {"rows": "Orders"}),
        ('{"orders":[],"Orders":[]}', {"rows": "Orders"}),
        ('{"books":[],"Orders":[]}', {"rows": "Orders"}),
        ('{"bids":[],"asks":[]}', {"rows": "bids"}),
        ("[]", {"rows": "Orders"}),
        ("[]", {"symbol_field": "Symbol"}),
    ],
)
def test_invalid_or_ambiguous_wrapper_never_becomes_an_empty_book(data, options):
    with pytest.raises(ValueError):
        parse_json(data, options)


def test_interpret_native_side_codes_only_from_an_explicit_vocabulary():
    # gocronx/matcher's order records use 1 and 2. Other engines use 1 and -1.
    spec = {"fields": {"side": "dir"}, "side_values": {"1": "bid", "2": "ask"}}
    expected = parse_json('{"symbol":"X","bids":[[3,2]],"asks":[[5,1]]}')
    csv = "symbol,dir,price,quantity\nX,1,3,2\nX,2,5,1"
    assert parse_csv(csv, spec) == expected
    assert (
        parse_json('[{"dir":1,"price":3,"quantity":2},{"dir":2,"price":5,"quantity":1}]', spec, "X")
        == expected
    )
    assert (
        parse_csv(
            csv.replace("X,1,", "X,B,").replace("X,2,", "X,S,"),
            {**spec, "side_values": {"B": "bid", "S": "ask"}},
        )
        == expected
    )
    with pytest.raises(ValueError, match="unmapped side code"):
        parse_csv(csv.replace("X,1,", "X,BUY,"), spec)
    with pytest.raises(ValueError, match="side"):
        parse_json('[{"dir":true,"price":1,"quantity":1}]', spec, "X")
    with pytest.raises(ValueError, match="inherit"):
        parse_json('{"symbol":"X","bids":[],"asks":[]}', spec)


@pytest.mark.parametrize(
    "sides",
    [
        {},
        {"A": "ask"},
        {"B": "buy", "S": "sell"},
        {"BUY": "ask", "A": "bid"},
        {"B": "bid", " A": "ask"},
        {"B": [], "A": "ask"},
        [],
        None,
    ],
)
def test_malformed_side_codes_rejected_even_for_empty_data(sides):
    with pytest.raises(ValueError, match="side"):
        parse_json("[]", {"side_values": sides})


def test_requested_market_cannot_fill_in_a_missing_mapped_column_or_hide_conflicts():
    mapping = {"symbol": "market"}
    with pytest.raises(ValueError, match="missing source column"):
        parse_csv("side,price,quantity\n", mapping, "X")
    with pytest.raises(ValueError, match="missing source column"):
        parse_json('[{"side":"buy","price":1,"quantity":1}]', mapping, "X")
    with pytest.raises(ValueError, match="conflicting symbol"):
        parse_csv("symbol,market,side,price,quantity\nY,X,buy,1,1", mapping, "X")
    good = parse_csv("symbol,market,side,price,quantity\nX,X,buy,1,1", mapping, "X")
    assert good.symbols == {"X"}


def test_implicit_remaining_quantity_cannot_collide_with_another_column_on_empty_input():
    with pytest.raises(ValueError, match="two fields"):
        parse_json("[]", {"owner": "remaining_quantity"})
    with pytest.raises(ValueError, match="two fields"):
        parse_csv("symbol,side,price,qty", {"fields": {"quantity": "qty", "order_id": "qty"}})
