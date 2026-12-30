"""Compare visible depth in packaged and price-keyed native exports."""

import json
from pathlib import Path

import pytest

from tracebook.snapshots.compare import compare
from tracebook.snapshots.read import parse_csv, parse_json

MAPS = Path(__file__).resolve().parents[1] / "examples/snapshots/rust"


def _map(name):
    return json.loads((MAPS / f"{name}-map.json").read_text())


def test_select_visible_depth_in_a_snapshot_package():
    # Minimal synthetic price-level rows in the orderbook-rs export shape.
    raw = """
    {"version":3,"snapshot":{"symbol":"X","asks":[],"bids":[
      {"price":4,"visible_quantity":8,"hidden_quantity":11,"orders":[{},{}]}
    ]}}
    """
    actual = parse_json(raw, _map("snapshot"))
    report = compare(actual, parse_json('{"symbol":"X","bids":[[4,8]],"asks":[]}'))
    assert report["matches"] and report["checked"] == ["depth"]
    assert "orders" in report["unchecked"]
    assert (
        parse_json(raw.replace('"hidden_quantity":11', '"hidden_quantity":0'), _map("snapshot"))
        == actual
    )
    with pytest.raises(ValueError, match=r"snapshot.bids\[0\]"):
        parse_json(raw.replace('"visible_quantity"', '"unknown"'), _map("snapshot"))


@pytest.mark.parametrize(
    "wrapper",
    [
        "[]",
        '{"snapshot":null}',
        '{"snapshot":{"books":[]}}',
        '{"snapshot":[]}',
        '{"bids":[],"asks":[],"snapshot":{"symbol":"X","bids":[],"asks":[]}}',
        '{"snapshot":{"symbol":"X","bids":[],"asks":[]},"symbol":"Y"}',
        '{"bogus":{"symbol":"X","bids":[],"asks":[]}}',
    ],
)
def test_book_selector_is_exact_and_cannot_mask_another_market(wrapper):
    with pytest.raises(ValueError):
        parse_json(wrapper, _map("snapshot"))


def test_mapping_cannot_request_two_payloads():
    with pytest.raises(ValueError, match="either book or rows"):
        parse_json("{}", {"rows": "Orders", "book": "snapshot"})
    with pytest.raises(ValueError, match="JSON object"):
        parse_csv("symbol,price,quantity,side", _map("snapshot"))


def test_keyed_depth_requires_both_keys_and_embedded_prices_to_agree_exactly():
    raw = """
    {"symbol":"X","bids":{"25.0":{"price":25,"visible_quantity":3,"orders":[]}},
     "asks":{"100":{"price":"1e2","visible_quantity":4,"orders":[]}}}
    """
    keyed = parse_json(raw, {**_map("serde"), "price_unit": "0.25"})
    assert keyed == parse_json('{"symbol":"X","bids":[[6.25,3]],"asks":[[25,4]]}')
    with pytest.raises(ValueError, match="disagrees"):
        parse_json(raw.replace('"price":25', '"price":25.0000000000000000001'), _map("serde"))
    with pytest.raises(ValueError, match="expected an array"):
        parse_json(raw)


@pytest.mark.parametrize(
    "data,reason",
    [
        ('{"symbol":"X","bids":{},"asks":[]}', "price-to-level"),
        ('{"symbol":"X","bids":{"1":2},"asks":{}}', "row object"),
        ('{"symbol":"X","bids":{"1":{"quantity":1}},"asks":{}}', "price"),
        ('{"symbol":"X","bids":{"1":{"price":1,"quantity":1,"order_id":2}},"asks":{}}', "queue"),
        (
            '{"symbol":"X","bids":{"1":{"price":1,"quantity":1},'
            '"1.00":{"price":1,"quantity":2}},"asks":{}}',
            "duplicate numeric",
        ),
        ("[]", "bid and ask"),
    ],
)
def test_ambiguous_price_keys_fail_validation(data, reason):
    with pytest.raises(ValueError, match=reason):
        parse_json(data, {"price_keys": True})


@pytest.mark.parametrize(
    "config",
    [
        {"price_keys": 1},
        {"price_keys": True, "rows": "orders"},
        {"price_keys": True, "fields": {"order_id": "id"}},
    ],
)
def test_price_keyed_depth_cannot_be_order_level_evidence(config):
    with pytest.raises(ValueError, match="price_keys"):
        parse_json('{"symbol":"X","bids":{},"asks":{}}', config)
