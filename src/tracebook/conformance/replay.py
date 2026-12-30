"""Portable comparison window for the offline replay viewer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from typing import Optional

from .compare import ConformanceReport, ReplayStep
from .model import Observation


def _observation(value: Optional[Observation]) -> Optional[dict]:
    if value is None:
        return None
    result = value.to_dict()
    # Preserve identifiers beyond JavaScript's safe integer range.
    for trade in result["trades"]:
        for key in ("buy_order_id", "sell_order_id"):
            trade[key] = str(trade[key])
    return result


def render_window(report: ConformanceReport, steps: Collection[ReplayStep]) -> dict:
    """Export only observed evidence, without local paths or raw adapter errors."""
    frames = []
    for event, ref, peer in steps:
        data = event.to_dict()
        for key in ("order_id", "owner", "timestamp_ns"):
            if data.get(key) is not None:
                data[key] = str(data[key])
        reordered = (
            peer is not None
            and ref.trades != peer.trades
            and Counter(ref.trades) == Counter(peer.trades)
        )
        frames.append(
            {
                "event": data,
                "reference": _observation(ref),
                "candidate": _observation(peer),
                "reordered": reordered,
            }
        )
    diff = report.divergence
    return {
        "format": "tracebook.replay.v1",
        "trace": report.trace_hash,
        "engine": report.candidate_engine.to_dict(),
        "config": report.config.to_dict(),
        "compared": report.compared_events,
        "total": report.event_count,
        "failure": (
            None
            if diff is None
            else {
                "index": diff.event_index,
                "path": diff.path,
                "category": diff.category,
                "operational": report.operational_failure,
            }
        ),
        "frames": frames,
    }
