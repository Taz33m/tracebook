"""A single explicit identifier policy covers every approved operation."""

import json
from io import BytesIO

import pytest

from tracebook.recording import (
    RecordingError,
    check_recording,
    translate_recording,
    validate_mapping,
)


def _mapping(**identifiers):
    return {
        "schema_version": 1,
        "reviewed": True,
        "operation_field": "/action",
        "identifiers": identifiers,
        "variants": [
            {
                "op": "new",
                "value": "A",
                "quantity_mode": "initial",
                "fields": {
                    "symbol": "/market",
                    "order_id": "/id",
                    "owner": "/account",
                    "side": {"constant": "BUY"},
                    "order_type": {"constant": "LIMIT"},
                    "price": "/px",
                    "quantity": "/qty",
                },
            },
            {"op": "cancel", "value": "D", "fields": {"symbol": "/market", "order_id": "/target"}},
        ],
    }


def _row(order, owner):
    return (
        json.dumps(dict(action="A", market="X", id=order, account=owner, px=20, qty=10)).encode()
        + b"\n"
    )


@pytest.mark.parametrize(
    ("policy", "native_id", "owner", "expected"),
    [
        ({"order_id": "first_seen"}, "private-order", 77, (1, 77)),
        ({"owner": "first_seen"}, 42, "private-owner", (42, 1)),
        (
            {"order_id": "first_seen", "owner": "first_seen"},
            "private-order",
            "private-owner",
            (1, 1),
        ),
    ],
)
def test_each_selected_namespace_is_numbered_independently(policy, native_id, owner, expected):
    rules = _mapping(**policy)
    stream = _row(native_id, owner)
    [event] = translate_recording(BytesIO(stream), rules)
    assert (event.order_id, event.owner) == expected
    report = check_recording(BytesIO(stream), rules, expected=[event])
    assert report["identifiers"] == {
        field: {"mode": "first_seen", "distinct": 1} for field in policy
    }
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize(
    "policy",
    [
        None,
        False,
        1,
        [],
        {},
        {"id": "first_seen"},
        {"order_id": "private"},
        {"owner": True},
        {"owner": {"mode": "first_seen"}},
        {"order_id": "first_seen", "symbol": "first_seen"},
    ],
)
def test_reject_ambiguous_or_partial_policies_before_any_input_is_read(policy):
    rules = _mapping()
    rules["identifiers"] = policy
    source = BytesIO(_row("private", 1))
    with pytest.raises(RecordingError, match="identifiers") as exc:
        translate_recording(source, rules)
    assert "private" not in str(exc.value) and source.tell() == 0


def test_policy_must_select_real_source_fields_and_exclude_raw_constants():
    rules = _mapping(owner="first_seen")
    fields = rules["variants"][0]["fields"]
    for value, reason in [
        ({"constant": 1}, "constant"),
        ({"constant": -1}, "constant"),
        ("/action", "operation_field"),
    ]:
        fields["owner"] = value
        with pytest.raises(RecordingError, match=f"fields.owner: first_seen cannot use .*{reason}"):
            validate_mapping(rules)
    del fields["owner"]
    with pytest.raises(RecordingError, match="identifiers.owner has no mapped field"):
        validate_mapping(rules)


@pytest.mark.parametrize(
    ("order", "owner", "field"),
    [
        ("private-order", 1, "order_id"),
        ("001", 1, "order_id"),
        (1, "private-owner", "owner"),
    ],
)
def test_integer_default_names_the_review_option_without_enabling_or_exposing_it(
    order, owner, field
):
    rules = _mapping()
    del rules["identifiers"]
    with pytest.raises(RecordingError, match=f"identifiers.{field} = 'first_seen'") as exc:
        check_recording(BytesIO(_row(order, owner)), rules)
    assert "private" not in str(exc.value)
    assert "identifiers" not in rules
    report = check_recording(BytesIO(_row(201, 901)), rules)
    assert "identifiers" not in report


@pytest.mark.parametrize(
    ("source", "kind", "oid", "owner"),
    [
        (
            b'{"action":"ADD","orderUUID":"private-a","participant_uuid":"private-b"}',
            "jsonl",
            "/orderUUID",
            "/participant_uuid",
        ),
        (
            b"Action,Client Order UUID,Owner UUID\nADD,private-a,private-b",
            "csv",
            "/Client Order UUID",
            "/Owner UUID",
        ),
        (
            b"action;order_uuid;owner_uuid\nADD;private-a;private-b",
            "csv-semicolon",
            "/order_uuid",
            "/owner_uuid",
        ),
    ],
)
def test_uuid_named_paths_are_review_candidates_without_samples_or_auto_numbering(
    source, kind, oid, owner
):
    from tracebook.recording import propose_mapping

    draft = propose_mapping(BytesIO(source), input_format=kind)
    fields = draft["variants"][0]["fields"]
    assert fields["order_id"] == oid and fields["owner"] == owner
    assert "private" not in json.dumps(draft)
    assert "identifiers" not in draft and draft["reviewed"] is False


def test_unqualified_uuid_and_conflicting_id_columns_stay_unresolved():
    from tracebook.recording import propose_mapping

    draft = propose_mapping(
        BytesIO(
            b'{"action":"add","orderId":"1","orderUUID":"a","uuid":"b","ownerId":1,"ownerUUID":"a"}'
        )
    )
    [variant] = draft["variants"]
    assert variant["fields"]["order_id"] is None
    assert variant["fields"]["owner"] is None
    candidates = variant["observations"]["field_candidates"]
    assert candidates["order_id"] == ["/orderId", "/orderUUID"]
    assert candidates["owner"] == ["/ownerId", "/ownerUUID"]


@pytest.mark.parametrize(("field", "value"), [("owner", "private"), ("order_id", 1), ("owner", 2)])
def test_policy_excludes_constants_in_unobserved_variants_before_numeric_conversion(field, value):
    rules = _mapping(owner="first_seen", order_id="first_seen")
    add = rules["variants"][0]
    alternate = {**add, "value": "other", "fields": {**add["fields"], field: {"constant": value}}}
    rules["variants"].append(alternate)
    stream = BytesIO(_row("order", "desk"))
    with pytest.raises(RecordingError) as exc:
        translate_recording(stream, rules)
    assert str(exc.value) == f"variants[2]: fields.{field}: first_seen cannot use a constant"
    assert stream.tell() == 0
