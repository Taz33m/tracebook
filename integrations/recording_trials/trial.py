"""Check the same reviewed mapping against frozen evidence or live native callbacks."""

from __future__ import annotations

from io import BytesIO

from tracebook.events import MarketEvent, replay_market_events
from tracebook.recording import (
    RecordingError,
    check_recording,
    propose_mapping,
    translate_recording,
)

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


def negative_controls(
    session: Session, capture: bytes, prefix: list[MarketEvent]
) -> dict[str, int]:
    """Require the real check path to catch each plausible, structurally valid bad review."""
    results = {}
    for mistake, op, field in (
        ("reversed_side", "new", "side"),
        ("replace_instead_of_reduce", "reduce", "op"),
        ("wrong_clock_origin", "new", "timestamp_ns"),
    ):
        first = next((i for i, event in enumerate(prefix, 1) if event.op == op), None)
        if first is None:
            raise ValueError(f"native prefix lacks {op} for {mistake}")
        mapping = reviewed_mapping(session)
        new, decrement, _ = mapping["variants"]
        if field == "side":
            new["fields"]["side"]["codes"] = [["True", "SELL"], ["False", "BUY"]]
        elif field == "op":
            decrement.update(op="replace", quantity_mode="remaining")
        else:
            new["fields"]["timestamp_ns"] = {
                "path": "/timestamp",
                "elapsed_since": "2019-05-22T00:00:00",
            }
        try:
            check_recording(BytesIO(capture), mapping, input_format=DIALECT, expected=prefix)
        except RecordingError as exc:
            if not str(exc).startswith(
                f"event {first}: differs from expected fields {field} at line "
            ):
                raise ValueError(f"unexpected failure for {mistake}: {exc}") from exc
            results[mistake] = first
        else:
            raise ValueError(f"incorrect mapping passed: {mistake}")
    return results
