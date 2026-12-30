"""Optional native L3 test on a nonempty prefix of a pinned historical command session."""

import json
import os
from dataclasses import replace
from io import BytesIO
from itertools import islice
from pathlib import Path

import pytest

from integrations.recording_trials.oracle import NativeRun
from integrations.recording_trials.runtime import native_runtime
from integrations.recording_trials.sessions import DIALECT, SESSIONS, reviewed_mapping
from tracebook.conformance.model import ConformanceConfig
from tracebook.conformance.reference import ReferenceEngineAdapter
from tracebook.recording._reconcile import reconcile_recording
from tracebook.snapshots.columns import Projection
from tracebook.snapshots.compare import compare
from tracebook.snapshots.read import parse_document

_COUNT = 2048


def _orders(side):
    """Read actual matching priority off the native linked queues."""
    level = side.head_pricelevel
    while level is not None:
        order = level.head_order
        while order is not None:
            yield dict(
                uid=str(order.uid),
                price=str(order.price),
                quantity=str(order.qty),
                leavesqty=str(order.leavesqty),
            )
            order = order.next
        level = level.next


@pytest.mark.skipif(
    not os.environ.get("TRACEBOOK_RECONCILE_CHECKOUT"),
    reason="requires the optional pinned PythonMatchingEngine runtime and ANA CSV",
)
def test_native_queues_match_gateway_dispatch_ranks_but_not_an_inverted_queue():
    session = SESSIONS[0]
    checkout = Path(os.environ["TRACEBOOK_RECONCILE_CHECKOUT"])
    raw = session.read(checkout)
    commands = b"".join(raw.splitlines(keepends=True)[: _COUNT + 1])
    ranks = {}
    with native_runtime(checkout, {session: raw}) as runtime:
        native = NativeRun(session, *runtime)
        reference = ReferenceEngineAdapter(ConformanceConfig(tick_size=0.0001))
        try:
            for i, event in enumerate(islice(native.events(), _COUNT), 1):
                # Assign from native dispatch arguments without consulting the recording parser.
                identity = ranks.setdefault(event.order_id, len(ranks) + 1)
                reference.execute(replace(event, order_id=identity), i)
            expected = parse_document(reference.snapshot().to_dict(), Projection())
        finally:
            reference.close()
        assert native.open_orders == 82 and len(native.fills) == 54
        book = dict(
            symbol="ANA",
            bids=list(_orders(native.book._bids)),
            asks=list(_orders(native.book._asks)),
        )
        assert sum(r["quantity"] != r["leavesqty"] for r in book["bids"] + book["asks"]) == 1

    def compare_book():
        projected = reconcile_recording(
            BytesIO(commands),
            {**reviewed_mapping(session), "identifiers": {"order_id": "first_seen"}},
            BytesIO(json.dumps({"index": _COUNT, "book": book}).encode()),
            input_format=DIALECT,
            actual_map={"order_id": "uid", "quantity": "leavesqty"},
        )
        return compare(expected, parse_document(projected, Projection()))

    result = compare_book()
    assert result["matches"] and result["levels"] == 20
    assert result["order_coverage"] == dict(
        expected=82, actual=82, shared_at_level=82, shared_priority_queues=17, owners_compared=0
    )
    queue = book["bids"]
    i = next(i for i, (a, b) in enumerate(zip(queue, queue[1:])) if a["price"] == b["price"])
    queue[i], queue[i + 1] = queue[i + 1], queue[i]
    wrong = compare_book()
    assert not wrong["matches"]
    assert wrong["differences"][0]["queue"]["first_shared_priority_change"]
