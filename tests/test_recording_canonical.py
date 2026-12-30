"""Keep canonical trace bytes and public event dictionaries stable."""

import json
from dataclasses import asdict, dataclass, field

import pytest

from tracebook.conformance.model import canonical_event_jsonl_line
from tracebook.events import MarketEvent


@pytest.mark.parametrize(
    "event",
    [
        MarketEvent("clear", "München"),
        MarketEvent("cancel", "A", order_id=2**64 - 1, timestamp_ns=0),
        MarketEvent("replace", "B", order_id=42, price=-0.0),
        MarketEvent("reduce", "B", order_id=99, quantity=0.0125),
        MarketEvent.from_mapping(
            {
                "op": "submit",
                "symbol": "A",
                "order_id": 4,
                "side": "SELL",
                "order_type": "MARKET",
                "quantity": 2,
                "owner": 3,
                "timestamp_ns": 1700000000000001000,
            }
        ),
    ],
)
def test_event_projection_matches_all_dataclass_fields_in_declaration_order(event):
    original = asdict(event)
    original["side"] = event.side.name if event.side is not None else None
    original["order_type"] = event.order_type.name
    assert list(event.to_dict().items()) == list(original.items())
    encoded = json.dumps(original, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert canonical_event_jsonl_line(event) == (encoded + "\n").encode()
    event.to_dict().clear()
    assert event.to_dict() == original


def test_user_defined_event_fields_still_receive_independent_deep_copies():
    @dataclass(frozen=True)
    class ExtendedEvent(MarketEvent):
        notes: list[str] = field(default_factory=list)

    event = ExtendedEvent("clear", "A", notes=["example"])
    payload = event.to_dict()
    assert payload["order_type"] == "LIMIT"
    assert payload["side"] is None
    payload["notes"].append("local")
    assert event.notes == ["example"]
