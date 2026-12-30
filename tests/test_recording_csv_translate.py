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


def test_csv_check_reports_first_different_event_and_physical_line():
    from tracebook.recording import check_recording

    expected = list(translate_recording(BytesIO(NATIVE), reviewed(), input_format="csv"))
    stream = NATIVE.replace(b"op,", b"comment,op,").replace(b"\nnew,", b'\n"one\ntwo",new,')
    stream = stream.replace(b"\ncancel,", b"\n,cancel,").replace(b",11,SELL", b",12,SELL")
    with pytest.raises(
        RecordingError, match="event 2: differs from expected fields order_id at line 4"
    ):
        check_recording(BytesIO(stream), reviewed(), input_format="csv", expected=expected)
    summary = check_recording(BytesIO(NATIVE), reviewed(), input_format="csv", expected=expected)
    assert summary["expected_trace_checked"] is True
    assert summary["operations"] == {"new": 2, "cancel": 1}


@pytest.mark.parametrize("kind", ["operation", "side"])
def test_csv_codes_must_be_reviewed_as_strings_even_when_all_digits(kind):
    from tracebook.recording import validate_mapping

    mapping = reviewed()
    if kind == "operation":
        mapping["variants"][-1]["value"] = 10
    else:
        mapping["variants"][0]["fields"]["side"] = {"path": "/side", "codes": [[1, "BUY"]]}
    validate_mapping(mapping)  # Integer JSON operation codes remain valid.
    with pytest.raises(RecordingError, match="CSV .*codes must be strings"):
        validate_mapping(mapping, input_format="csv")
    stream = BytesIO(NATIVE)
    with pytest.raises(RecordingError, match="CSV .*codes must be strings"):
        translate_recording(stream, mapping, input_format="csv")
    assert stream.tell() == 0


def test_invalid_input_format_fails_even_before_stream_iteration():
    stream = BytesIO(NATIVE)
    with pytest.raises(RecordingError, match="input_format"):
        translate_recording(stream, reviewed(), input_format="guess")
    assert stream.tell() == 0


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (b",10,BUY", b",1.00E+1,BUY", "original digits"),
        (b",10,BUY", b",0010,BUY", "without padding"),
        (b",100.0,", b',"1,000.00",', "no grouping"),
        (b",1.5,", b',"1,5",', "no grouping"),
        (b",1.5,", b",0.10000000000000001,", "lose precision"),
        (b",1.5,", b",1e-900,", "lose precision"),
        (b",1.5,", b",1e900,", "lose precision"),
    ],
)
def test_spreadsheet_conversions_fail_at_the_native_field_without_echoing_values(
    before, after, message
):
    data = NATIVE.replace(before, after)
    with pytest.raises(RecordingError, match=f"line 2: new.*{message}") as exc:
        list(translate_recording(BytesIO(data), reviewed(), input_format="csv"))
    assert after.decode().strip(",") not in str(exc.value)


def test_csv_large_integer_ids_and_nanoseconds_remain_exact():
    data = NATIVE.replace(b",10,", b",9007199254740993,").replace(
        b",123\n", b",1701000000000000001\n"
    )
    first, _, last = translate_recording(BytesIO(data), reviewed(), input_format="csv")
    assert first.order_id == last.order_id == 9007199254740993
    assert first.timestamp_ns == 1701000000000000001


def test_tabular_dialects_share_column_validation_and_normalized_output():
    from tracebook.recording import check_recording, validate_mapping

    data = NATIVE.replace(b",", b";")
    opts = {"input_format": "csv-semicolon"}
    draft = propose_mapping(BytesIO(data), **opts)
    assert draft["observations"]["input_format"] == "csv-semicolon"
    assert draft["variants"] == propose_mapping(BytesIO(NATIVE), input_format="csv")["variants"]
    expected = list(translate_recording(BytesIO(NATIVE), reviewed(), input_format="csv"))
    summary = check_recording(BytesIO(data), reviewed(), expected=expected, **opts)
    assert summary == check_recording(
        BytesIO(NATIVE), reviewed(), expected=expected, input_format="csv"
    )
    invalid = reviewed()
    invalid["variants"][0]["value"] = 1
    with pytest.raises(RecordingError, match="CSV operation codes must be strings"):
        validate_mapping(invalid, **opts)
