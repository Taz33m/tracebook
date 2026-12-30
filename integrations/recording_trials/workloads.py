"""Stage fixed-shape CLI workloads outside the measured processes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tracebook.conformance import copy_bundled_conformance_suite
from tracebook.conformance.model import canonical_event_jsonl_line
from tracebook.events import MarketEvent
from tracebook.recording import translate_recording

from .sessions import DIALECT, Session, reviewed_mapping


@dataclass(frozen=True)
class Workload:
    source: Path
    input_format: str
    mapping: Path
    expected: Path
    count: int
    trace_sha256: str


def _stage(
    source: Path, input_format: str, mapping: dict, events: Iterable[MarketEvent]
) -> Workload:
    rules = source.with_name("reviewed.json")
    rules.write_text(json.dumps(mapping), encoding="utf-8")
    expected = source.with_name("expected.jsonl")
    digest = hashlib.sha256()
    count = 0
    with expected.open("xb") as handle:
        for count, event in enumerate(events, 1):
            line = canonical_event_jsonl_line(event)
            handle.write(line)
            digest.update(line)
    return Workload(source, input_format, rules, expected, count, "sha256:" + digest.hexdigest())


def historical(directory: Path, checkout: Path, session: Session) -> Workload:
    """Require an exact native dispatch digest before using the staged comparison file."""
    source = directory / "native.csv"
    source.write_bytes(session.read(checkout))
    mapping = reviewed_mapping(session)
    events = translate_recording(source, mapping, input_format=DIALECT)
    workload = _stage(source, DIALECT, mapping, events)
    pin = json.loads(Path(__file__).with_name("expected.json").read_bytes())[session.ticker]
    if workload.trace_sha256 != pin["trace_sha256"] or workload.count != pin["commands"]:
        raise ValueError("staged expected fixture differs from pinned native dispatches")
    return workload


_CODES = {"new": 10, "reduce": 11, "replace": 12, "cancel": 20, "clear": 99}


def _nested_rules() -> dict:
    common = {"symbol": "/payload~1v2/symbol", "timestamp_ns": "/header/time"}
    order = {**common, "order_id": "/payload~1v2/order_id"}
    size = {**order, "quantity": "/payload~1v2/quantity"}
    amendment = {**size, "price": {"path": "/payload~1v2/price", "optional": True}}
    submit = {
        **amendment,
        "side": {"path": "/payload~1v2/side", "codes": [[1, "BUY"], [2, "SELL"]]},
        "order_type": "/payload~1v2/order_type",
        "owner": "/payload~1v2/owner",
    }
    return {
        "schema_version": 1,
        "reviewed": True,
        "operation_field": "/header/action",
        "variants": [
            {"value": _CODES[op], "op": op, "quantity_mode": mode, "fields": fields}
            for op, mode, fields in [
                ("new", "initial", submit),
                ("reduce", "removed", size),
                ("replace", "remaining", amendment),
                ("cancel", None, order),
                ("clear", None, common),
            ]
        ],
    }


def nested(directory: Path, blocks: int = 1024) -> Workload:
    """Wrap bundled v2 commands as nested JSONL with typed codes and large text IDs."""
    suite = copy_bundled_conformance_suite(directory / "suite", suite_version="v2")
    templates = [
        json.loads(line)
        for case in suite.cases
        for line in case.events_path.read_bytes().splitlines()
    ]
    source = directory / "native.jsonl"

    def generate() -> Iterable[MarketEvent]:
        with source.open("xb") as handle:
            for block in range(blocks):
                for index, template in enumerate(templates):
                    order = dict(template)
                    order["timestamp_ns"] = 10**18 + block * len(templates) + index
                    if "order_id" in order:
                        order["order_id"] += 2**53 + block * 10_000
                    # The expected event comes from the normalized command before wrapping.
                    expected = MarketEvent.from_mapping(order)
                    header = {"action": _CODES[order.pop("op")], "time": order.pop("timestamp_ns")}
                    if "order_id" in order:
                        order["order_id"] = str(order["order_id"])
                    if "side" in order:
                        order["side"] = {"BUY": 1, "SELL": 2}[order["side"]]
                    row = {"header": header, "payload/v2": order}
                    handle.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
                    yield expected

    return _stage(source, "jsonl", _nested_rules(), generate())
