"""Reviewed CSV command mappings enter the same source-ordered replay path."""

from io import BytesIO

import pytest

from tracebook.events import load_market_events
from tracebook.recording import RecordingError, propose_mapping, translate_recording

NATIVE = (
    b"op,symbol,order_id,side,order_type,price,quantity,owner,timestamp_ns\n"
    b"new,BTCUSD,10,BUY,LIMIT,100.0,1.5,4,123\n"
    b"new,BTCUSD,11,SELL,MARKET,,1,5,124\n"
    b"cancel,BTCUSD,10,,,,,,125\n"
)


def reviewed():
    draft = propose_mapping(BytesIO(NATIVE), input_format="csv")
    draft["reviewed"] = True
    new, cancel = draft["variants"]
    new.update(op="new", quantity_mode="initial")
    new["fields"]["price"] = {"path": "/price", "optional": True}
    cancel["op"] = "cancel"
    return draft


def test_csv_commands_match_existing_market_event_loader(tmp_path):
    file = tmp_path / "events.csv"
    file.write_bytes(NATIVE.replace(b",,125", b",-1,125"))
    assert list(translate_recording(file, reviewed(), input_format="csv")) == load_market_events(
        file
    )


def test_optional_cells_do_not_authorize_missing_headers():
    data = b"\n" + NATIVE.replace(b",price,", b",px,")
    with pytest.raises(RecordingError, match="line 2: CSV header missing mapped column /price"):
        list(translate_recording(BytesIO(data), reviewed(), input_format="csv"))


def test_nested_json_paths_cannot_be_reused_for_flat_csv_without_review():
    draft = reviewed()
    draft["variants"][0]["fields"]["symbol"] = "/order/symbol"
    with pytest.raises(RecordingError, match="single column.*escape"):
        list(translate_recording(BytesIO(NATIVE), draft, input_format="csv"))


def test_empty_required_cell_fails_even_when_optional_for_another_variant():
    with pytest.raises(RecordingError, match=r"line 3: new.quantity \(/quantity\): empty CSV cell"):
        list(
            translate_recording(
                BytesIO(NATIVE.replace(b",,1,5", b",,,5")), reviewed(), input_format="csv"
            )
        )


def test_unmapped_owner_on_cancel_may_be_blank_without_changing_real_ownership():
    events = list(translate_recording(BytesIO(NATIVE), reviewed(), input_format="csv"))
    assert [e.owner for e in events] == [4, 5, -1]
