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
