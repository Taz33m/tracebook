"""Opt-in native evidence for treating the pinned sessions' CSV UIDs as exact text."""

import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from integrations.recording_trials.evidence import compare_fills, projected_fills
from integrations.recording_trials.oracle import NativeRun
from integrations.recording_trials.runtime import native_runtime
from integrations.recording_trials.sessions import DIALECT, SESSIONS, reviewed_mapping
from tracebook.events import replay_market_events
from tracebook.recording import check_recording, translate_recording


@pytest.mark.skipif(
    not os.environ.get("TRACEBOOK_ID_TRIAL_CHECKOUT"),
    reason="requires the pinned PythonMatchingEngine runtime and historical order sessions",
)
@pytest.mark.parametrize(
    ("session", "orders", "fills"),
    [(SESSIONS[0], 13_604, 996), (SESSIONS[1], 145_021, 12_812)],
    ids=["ana", "san"],
)
def test_every_first_seen_reference_agrees_with_native_dispatch_and_ordered_fills(
    session, orders, fills
):
    checkout = Path(os.environ["TRACEBOOK_ID_TRIAL_CHECKOUT"])
    source = session.read(checkout)
    mapping = {**reviewed_mapping(session), "identifiers": {"order_id": "first_seen"}}
    # Rank upstream dispatch arguments independently. The native numeric IDs
    # and the CSV spellings are one-to-one on these two verified inputs.
    ranks = {}
    with native_runtime(checkout, {session: source}) as runtime:
        native = NativeRun(session, *runtime)

        def expected():
            for event in native.events():
                rank = ranks.setdefault(event.order_id, len(ranks) + 1)
                yield replace(event, order_id=rank)

        report = check_recording(
            BytesIO(source), mapping, input_format=DIALECT, expected=expected()
        )
        assert report["identifiers"]["order_id"]["distinct"] == len(ranks) == orders
        assert report["events"] == len(native.gateway.hist_orders)
        replay = replay_market_events(
            translate_recording(BytesIO(source), mapping, input_format=DIALECT), tick_size=0.0001
        )
        assert replay.applied_events == report["events"]
        assert sum(map(len, replay.active_order_ids.values())) == native.open_orders == 0
        observed = projected_fills(replay)
        assert len(observed) == len(native.fills) == fills
        compare_fills(
            [
                replace(fill, buy_id=ranks[fill.buy_id], sell_id=ranks[fill.sell_id])
                for fill in native.fills
            ],
            observed,
        )
