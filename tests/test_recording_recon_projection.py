"""The private recording projection leaves ordinary standalone snapshot semantics intact."""

import pytest

from tracebook.snapshots.columns import Projection
from tracebook.snapshots.read import _NativeOrders, parse_csv, parse_json


@pytest.mark.parametrize(
    ("parse", "text", "raw_id"),
    [
        (parse_json, '[{"symbol":"X","side":"bid","price":2,"quantity":4,"uid":1}]', 1),
        (parse_json, '{"symbol":"X","asks":[],"bids":[{"price":2,"quantity":4,"uid":"1"}]}', "1"),
        (parse_csv, "symbol,side,price,quantity,uid\nX,bid,2,4,1\n", "1"),
    ],
)
def test_typed_order_resolution_runs_before_snapshot_id_coercion_only_on_request(
    parse, text, raw_id
):
    fields = {"order_id": "uid"}
    calls = []

    def resolve(row, location):
        calls.append((row["uid"], location))
        return {**row, "uid": 17}

    def order_id(mapping):
        observed = parse(text, mapping)
        [queue] = observed.levels.values()
        return queue[0].order_id

    assert order_id(Projection(fields=fields)) == "1"
    assert order_id(_NativeOrders(fields=fields, resolve=resolve)) == "17"
    assert order_id(fields) == "1"
    [(token, location)] = calls
    assert token == raw_id and location
