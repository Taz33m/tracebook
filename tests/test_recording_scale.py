"""Scale trials check behavior and output identity, never machine-dependent timings."""

import hashlib
import json

import pytest

from integrations.recording_trials.workloads import historical, nested
from integrations.recording_trials.sessions import Session
from tracebook.events import iter_market_events
from tracebook.recording import check_recording


def test_nested_workload_preserves_all_instructions_and_large_ids(tmp_path):
    workload = nested(tmp_path, blocks=2)
    assert workload.count == 128
    summary = check_recording(
        workload.source,
        json.loads(workload.mapping.read_bytes()),
        expected=iter_market_events(workload.expected),
    )
    assert summary["events"] == workload.count
    assert summary["trace_sha256"] == workload.trace_sha256
    assert set(summary["operations"]) == {"new", "cancel", "replace", "clear", "reduce"}
    assert set(summary["order_types"]) == {"LIMIT", "MARKET", "FOK", "IOC"}
    events = list(iter_market_events(workload.expected))
    assert events[0].order_id > 2**53
    assert events[64].order_id == events[0].order_id + 10_000
    assert events[127].timestamp_ns - events[0].timestamp_ns == 127


def test_historical_workload_refuses_a_valid_but_unpinned_translation(tmp_path):
    body = b"ordtype;uid;is_buy;qty;price;timestamp\ncancel;17;;;;2019-05-23 00:00:01\n"
    session = Session("ana", len(body), hashlib.sha256(body).hexdigest())
    source = tmp_path / session.path
    source.parent.mkdir(parents=True)
    source.write_bytes(body)
    with pytest.raises(ValueError, match="differs from pinned native dispatches"):
        historical(tmp_path, tmp_path, session)
