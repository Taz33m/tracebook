"""Profile command exports without treating resting snapshots as command logs."""

import json
from io import BytesIO

import pytest

from tracebook.recording import RecordingError, propose_mapping


def inspect(table, **kwargs):
    return propose_mapping(BytesIO(table.encode()), input_format="csv", **kwargs)


def test_csv_variant_profiler_filters_always_empty_columns_without_type_coercion():
    draft = inspect(
        "action,sym,oid,qty,delta,price,private\n"
        "01,X,77,10,,25,secret-data\n"
        "1,X,77,,2,,secret-data\n"
    )
    first, second = draft["variants"]
    assert draft["operation_field"] == "/action"
    assert draft["observations"]["input_format"] == "csv"
    assert [first["value"], second["value"]] == ["01", "1"]
    assert first["fields"]["quantity"] == "/qty"
    assert second["fields"]["quantity"] == "/delta"
    assert "price" not in second["fields"]
    assert draft["observations"]["fields"]["/price"] == {
        "types": {"empty": 1, "string": 1},
        "missing": 0,
    }
    assert "secret-data" not in json.dumps(draft)


@pytest.mark.parametrize(
    "rows",
    [
        "market,direction,px,open,client_id\nX,sell,100,6,2",
        "symbol,side,price,quantity\nX,buy,5,6",
        "action,type,sym\nADD,L,X",
    ],
)
def test_book_rows_and_competing_operation_columns_require_explicit_resolution(rows):
    with pytest.raises(RecordingError, match="CSV operation column.*--operation-field"):
        inspect(rows)


def test_explicit_selector_supports_literal_csv_names_with_path_separators():
    draft = inspect("msg/verb~,Symbol\nC,ABC", operation_field="/msg~1verb~0")
    assert draft["variants"][0]["value"] == "C"
    assert draft["variants"][0]["fields"]["symbol"] == "/Symbol"


def test_blank_command_codes_report_physical_row():
    with pytest.raises(RecordingError, match="line 3: operation field /op: empty CSV cell"):
        inspect("op,sym\nADD,x\n,y")


@pytest.mark.parametrize("code", ["LIMIT", "bid", "BUY", "trade", "snapshot", "heartbeat"])
def test_instruction_or_observation_is_not_assumed_to_be_a_command(code):
    with pytest.raises(RecordingError, match="line 2: /type .*non-command"):
        inspect(f"type,symbol,price,quantity\n{code},Y,10,3")


def test_explicit_csv_selector_can_disambiguate_a_side_encoded_command():
    draft = inspect("type,symbol\nBUY,ABC", operation_field="/type")
    assert draft["variants"][0]["op"] is None
    assert draft["variants"][0]["observations"]["suggested_op"] is None


def test_missing_or_nested_selector_points_to_csv_header():
    with pytest.raises(RecordingError, match="line 1: CSV header missing mapped column /action"):
        inspect("verb,side\nnew,B", operation_field="/action")
    with pytest.raises(RecordingError, match="single column"):
        inspect("op/verb,side\nnew,B", operation_field="/op/verb")


def test_human_readable_header_aliases_keep_exact_escaped_links():
    draft = inspect(
        "Message Type,Market,Client ID,Order Type,Order Qty,Price Ticks,Trader ID,Time Ns\n"
        "ADD,SAFE,66,L,2,1550,12,789"
    )
    assert draft["operation_field"] == "/Message Type"
    assert draft["variants"][0]["fields"] == {
        "symbol": "/Market",
        "order_id": "/Client ID",
        "order_type": "/Order Type",
        "side": None,
        "quantity": "/Order Qty",
        "price": {"path": "/Price Ticks", "scale": None},
        "owner": "/Trader ID",
        "timestamp_ns": "/Time Ns",
    }


def test_competing_client_and_engine_ids_stay_unresolved():
    draft = inspect("Command,Order ID,client_id,Symbol\nCANCEL,22,10,X")
    variant = draft["variants"][0]
    assert variant["fields"]["order_id"] is None
    assert variant["observations"]["field_candidates"]["order_id"] == ["/Order ID", "/client_id"]


def test_numeric_spelling_counts_surface_identifier_damage_without_exposing_values():
    draft = inspect("op,id,px\n" "01,456789123,2.5\n" "01,000045,12345.67\n" "01,9.87E+15,\n")
    rule = draft["variants"][0]
    assert rule["value"] == "01"
    fields = rule["observations"]["fields"]
    assert fields["/id"]["numeric_text"] == {
        "integer": 1,
        "noncanonical_integer": 1,
        "exponent": 1,
    }
    assert fields["/px"]["numeric_text"] == {"decimal": 2}
    assert fields["/id"]["types"] == {"string": 3}
    for private in ("456789123", "000045", "9.87E+15", "12345.67"):
        assert private not in json.dumps(draft)


def test_reused_header_paths_keep_sparse_field_counts_and_escaped_column_identity():
    data = "order/id,qty,command~,order~1id\n" + "001,10,A,\n,2,R,9\n" * 500 + "002,,A,\n"
    draft = inspect(data, operation_field="/command~0")
    fields = draft["observations"]["fields"]
    assert fields["/order~1id"]["types"] == {"string": 501, "empty": 500}
    assert fields["/order~01id"]["types"] == {"string": 500, "empty": 501}
    assert fields["/qty"]["types"] == {"string": 1000, "empty": 1}
    assert draft["variants"][0]["observations"]["rows"] == 501
    assert draft["variants"][1]["observations"]["rows"] == 500


@pytest.mark.parametrize("flag", ["is_buy", "Is Sell", "IS-BID", "isAsk"])
def test_flag_direction_and_uid_require_explicit_meanings(flag):
    draft = inspect(f"command,{flag},UID,sym,qty,price\nADD,True,417,X,2,15")
    [rule] = draft["variants"]
    assert rule["fields"]["side"] == {"path": f"/{flag}", "codes": []}
    assert rule["fields"]["order_id"] is None
    assert rule["observations"]["field_candidates"]["order_id"] == ["/UID"]
    assert "True" not in json.dumps(draft)


def test_opposing_flags_remain_ambiguous():
    [rule] = inspect("action,is_buy,is_sell,UID,id\nnew,0,1,34,70")["variants"]
    assert rule["fields"]["side"] is None
    assert rule["fields"]["order_id"] is None
    assert rule["observations"]["field_candidates"]["side"] == ["/is_buy", "/is_sell"]


def test_csv_overall_shape_combines_late_variants_without_promoting_variant_hints():
    draft = inspect(
        "action,qty,timestamp\n" + "NEW,1.5,2019-05-23T00:00:01\n" * 300 + "CANCEL,,\nREDUCE,2,\n"
    )
    profile = draft["observations"]
    assert profile["rows"] == 302
    assert profile["fields"] == {
        "/action": {"missing": 0, "types": {"string": 302}},
        "/qty": {"missing": 0, "types": {"string": 301, "empty": 1}},
        "/timestamp": {"missing": 0, "types": {"string": 300, "empty": 2}},
    }
    new, cancel, reduce = [item["observations"]["fields"] for item in draft["variants"]]
    assert new["/timestamp"]["calendar_text"] == 300
    assert new["/qty"]["numeric_text"] == {"decimal": 300}
    assert cancel["/qty"] == {"missing": 0, "types": {"empty": 1}}
    assert reduce["/qty"]["numeric_text"] == {"integer": 1}
