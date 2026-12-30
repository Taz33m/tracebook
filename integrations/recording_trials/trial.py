"""Check the same reviewed mapping against frozen evidence or live native callbacks."""

from __future__ import annotations

from io import BytesIO

from tracebook.events import replay_market_events
from tracebook.recording import check_recording, propose_mapping, translate_recording

from .evidence import compare_evidence, compare_fills, fill_digest, projected_fills
from .oracle import NativeRun
from .sessions import DIALECT, Session, reviewed_mapping


def evaluate(
    session: Session, capture: bytes, expected: dict, native: NativeRun | None = None
) -> dict:
    mapping = reviewed_mapping(session)
    profile = propose_mapping(
        BytesIO(capture), input_format=DIALECT, operation_field=mapping["operation_field"]
    )
    if {v["value"] for v in profile["variants"]} != {v["value"] for v in mapping["variants"]}:
        raise ValueError("native operation vocabulary differs from reviewed rules")

    check = check_recording(
        BytesIO(capture),
        mapping,
        input_format=DIALECT,
        expected=native.events() if native is not None else None,
    )
    if check["events"] != profile["observations"]["rows"]:
        raise ValueError("inspection and translation disagree on command count")
    if check["trace_sha256"] != expected["trace_sha256"]:
        raise ValueError("trace_sha256 differs from native dispatches")
    # Four decimal places are enough for the finer of these two input grids.
    replay = replay_market_events(
        translate_recording(BytesIO(capture), mapping, input_format=DIALECT),
        matching_algorithm="fifo",
        tick_size=0.0001,
        strict=True,
    )
    fills = projected_fills(replay)
    active = sum(map(len, replay.active_order_ids.values()))
    if native is not None:
        compare_fills(native.fills, fills)
        if native.open_orders != active:
            raise ValueError("different final active order counts")
    observed = {
        "commands": replay.applied_events,
        "operations": check["operations"],
        "trace_sha256": check["trace_sha256"],
        "fills": len(fills),
        "fills_sha256": fill_digest(fills),
        "active": active,
    }
    compare_evidence(expected, observed)
    return observed
