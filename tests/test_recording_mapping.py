"""A selector and observed shapes alone cannot authorize a translation."""

from io import BytesIO

import pytest

from tracebook.recording import RecordingError, propose_mapping, validate_mapping


def mapping(*variants):
    return {
        "schema_version": 1,
        "reviewed": True,
        "operation_field": "/op",
        "variants": list(variants),
    }


def variant(op, **fields):
    return {"value": op, "op": op, "fields": {"symbol": "/sym", **fields}}


def test_unreviewed_and_unresolved_mappings_are_never_runnable():
    draft = propose_mapping(BytesIO(b'{"op":"clear","sym":"X"}'))
    for flag in (False, 1, "true", None):
        draft["reviewed"] = flag
        with pytest.raises(RecordingError, match="review every variant"):
            validate_mapping(draft)
    draft["reviewed"] = True
    with pytest.raises(RecordingError, match="choose op"):
        validate_mapping(draft)
    draft["variants"][0]["op"] = "clear"
    validate_mapping(draft)


def test_typed_unique_variant_values():
    rule = variant("clear")
    validate_mapping(mapping(dict(rule, value="1"), dict(rule, value=1)))
    with pytest.raises(RecordingError, match=r"variants\[1\]: duplicate"):
        validate_mapping(mapping(rule, rule))
    with pytest.raises(RecordingError, match="code"):
        validate_mapping(mapping(dict(rule, value=True)))


@pytest.mark.parametrize(
    ("op", "fields", "mode"),
    [
        ("new", {"order_id": "/id", "side": "/side", "order_type": "/kind"}, "initial"),
        ("reduce", {"order_id": "/id"}, "removed"),
        ("replace", {"order_id": "/id"}, "remaining"),
    ],
)
def test_quantity_semantics_must_match_target_operation(op, fields, mode):
    item = variant(op, quantity="/qty", **fields)
    with pytest.raises(RecordingError, match=f"quantity_mode '{mode}'"):
        validate_mapping(mapping(item))
    validate_mapping(mapping(dict(item, quantity_mode=mode)))


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (dict(mapping(), schema_version=True), "schema_version"),
        (dict(mapping(), approved=True), "unexpected key"),
        (dict(mapping(), operation_field=None), "operation_field"),
        (mapping(), "expected 1"),
        (mapping(variant("clear", quantity="/qty")), "unexpected key"),
        (mapping(variant("reduce", order_id="/id")), "requires fields quantity"),
        (mapping(variant("replace", order_id="/id")), "price and/or quantity"),
        (mapping(variant("cancel", order_id=None)), "fields.order_id"),
        (mapping(dict(variant("clear"), quantity_mode="remaining")), "quantity_mode null"),
    ],
)
def test_unknown_or_incomplete_rules_are_rejected(data, error):
    with pytest.raises(RecordingError, match=error):
        validate_mapping(data)


def test_limit_orders_cannot_be_declared_without_a_price():
    item = variant(
        "new", order_id="/id", side="/dir", order_type={"constant": "LIMIT"}, quantity="/qty"
    )
    item["quantity_mode"] = "initial"
    with pytest.raises(RecordingError, match="require a price"):
        validate_mapping(mapping(item))
    item["fields"]["order_type"]["constant"] = "MARKET"
    validate_mapping(mapping(item))


def test_all_declared_instruction_codes_must_be_translatable():
    item = variant(
        "new",
        order_id="/id",
        side="/dir",
        quantity="/q",
        order_type={"path": "/t", "codes": [["M", "MARKET"], ["I", "IOC"]]},
    )
    item["quantity_mode"] = "initial"
    with pytest.raises(RecordingError, match="require a price"):
        validate_mapping(mapping(item))
    item["fields"]["price"] = {"path": "/px", "optional": True}
    validate_mapping(mapping(item))
