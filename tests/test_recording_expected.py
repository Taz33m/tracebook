"""Expected recordings use the normalized replay parser, including late validation."""

from contextlib import closing

import pytest

from tracebook.events import MarketEvent, MarketReplayError, iter_market_events, load_market_events


@pytest.mark.parametrize(
    ("extension", "data"),
    [
        ("jsonl", '\n{"op":"clear","symbol":"X"}\n{"op":"cancel","order_id":0,"symbol":"X"}'),
        ("ndjson", '{"op":"clear","symbol":"X"}\n{"op":"new","op":"cancel"}'),
        ("csv", "op,symbol,order_id\r\nclear,X,\r\ncancel,X,0"),
        ("json", '{"events":[{"op":"clear","symbol":"X"},{"op":"cancel","symbol":"X"}]}'),
    ],
)
def test_stream_validates_events_on_demand_with_same_diagnostic_as_list(tmp_path, extension, data):
    path = tmp_path / f"events.{extension}"
    events = iter_market_events(path)
    path.write_text(data, encoding="utf-8-sig")
    with closing(events):
        assert next(events) == MarketEvent("clear", "X")
        with pytest.raises(MarketReplayError) as lazy:
            next(events)
    with pytest.raises(MarketReplayError) as eager:
        load_market_events(path)
    assert str(lazy.value) == str(eager.value)
