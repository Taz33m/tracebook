"""Preserve all v2 commands, including intentional engine rejections, through a native envelope."""

import json
from io import BytesIO

from tracebook.conformance import copy_bundled_conformance_suite
from tracebook.conformance.model import trace_sha256
from tracebook.recording import check_recording, propose_mapping


def _wrap(line):
    order = json.loads(line)
    code = {"new": 10, "reduce": 11, "replace": 12, "cancel": 20, "clear": 99}[order.pop("op")]
    if "order_id" in order:
        order["order_id"] = str(order["order_id"])
    if "side" in order:
        order["side"] = {"BUY": 1, "SELL": 2}[order["side"]]
    return json.dumps({"header": {"action": code}, "payload": order}).encode() + b"\n"


def test_one_reviewed_mapping_preserves_every_adversarial_suite_command(tmp_path):
    suite = copy_bundled_conformance_suite(tmp_path / "suite", suite_version="v2")
    sources = {
        case.name: b"".join(_wrap(line) for line in case.events_path.read_bytes().splitlines())
        for case in suite.cases
    }
    mapping = propose_mapping(BytesIO(b"".join(sources.values())))
    assert mapping["operation_field"] == "/header/action"
    rules = {
        10: ("new", "initial"),
        11: ("reduce", "removed"),
        12: ("replace", "remaining"),
        20: ("cancel", None),
        99: ("clear", None),
    }
    assert {item["value"] for item in mapping["variants"]} == set(rules)
    for item in mapping["variants"]:
        item["op"], item["quantity_mode"] = rules[item["value"]]
        fields = item["fields"]
        if item["op"] == "new":
            fields["side"] = {"path": fields["side"], "codes": [[1, "BUY"], [2, "SELL"]]}
        if "price" in fields:
            fields["price"] = {"path": fields["price"], "optional": True}
    mapping["reviewed"] = True
    for case in suite.cases:
        events = case.load_events()
        summary = check_recording(BytesIO(sources[case.name]), mapping, expected=events)
        assert summary["trace_sha256"] == trace_sha256(events), case.name


def test_flat_csv_export_preserves_all_v2_trace_hashes_and_instruction_types(tmp_path):
    import csv
    from io import StringIO

    suite = copy_bundled_conformance_suite(tmp_path / "suite", suite_version="v2")
    columns = [
        "symbol",
        "op",
        "order_id",
        "timestamp_ns",
        "owner",
        "price",
        "quantity",
        "side",
        "order_type",
    ]

    def export(cases):
        text = StringIO(newline="")
        writer = csv.DictWriter(text, columns, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for case in cases:
            writer.writerows(
                json.loads(line) for line in case.events_path.read_bytes().splitlines()
            )
        return BytesIO(text.getvalue().encode("utf-8-sig"))

    mapping = propose_mapping(export(suite.cases), input_format="csv")
    rules = {
        "new": "initial",
        "reduce": "removed",
        "replace": "remaining",
        "clear": None,
        "cancel": None,
    }
    assert {item["value"] for item in mapping["variants"]} == set(rules)
    for item in mapping["variants"]:
        op = item["value"]
        item.update(op=op, quantity_mode=rules[op])
        if op in {"new", "replace"}:
            item["fields"]["price"] = {"path": "/price", "optional": True}
    mapping["reviewed"] = True
    types = set()
    for case in suite.cases:
        events = case.load_events()
        summary = check_recording(export([case]), mapping, input_format="csv", expected=events)
        assert summary["trace_sha256"] == trace_sha256(events), case.name
        types.update(summary["order_types"])
    assert types == {"MARKET", "LIMIT", "IOC", "FOK"}
