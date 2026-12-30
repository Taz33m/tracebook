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
