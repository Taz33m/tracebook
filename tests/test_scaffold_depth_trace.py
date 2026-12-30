"""A saved failure is a normalized, rerunnable prefix and never replaces an existing file."""

import hashlib

import pytest

from integrations.adapter_depth.control import Control
from tracebook.conformance import run_conformance
from tracebook.events import load_market_events
from tracebook.scaffold.depth import probe
from tracebook.scaffold.depth._cases import plan
from tracebook.scaffold.depth._trace import destination, save


def limited(config):
    return Control(config, levels=3, orders=2)


def test_save_first_in_probe_order_and_omit_every_unexecuted_event(tmp_path):
    report = probe(limited, levels=10, orders=5)
    first = report["first_failure"]
    assert first["name"] == "bids-levels" and first["event_index"] == 4
    assert "path" not in first
    output = destination(tmp_path / "a trace.jsonl")
    save(output, plan(**report["limits"]), first)
    assert first["path"] == str(output)
    assert "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest() == first["trace_sha256"]
    events = load_market_events(output)
    assert len(events) == 4 == first["event_count"]
    replay = run_conformance(events, limited)
    assert replay.divergence.to_dict() == report["checks"][0]["divergence"]


def test_exclusive_publication_rechecks_the_output_after_candidate_execution(tmp_path):
    target = destination(tmp_path / "queue.ndjson")
    target.write_bytes(b"concurrent artifact")
    first = probe(limited)["first_failure"]
    with pytest.raises(ValueError, match="already exists"):
        save(target, plan(16, 16), first)
    assert target.read_bytes() == b"concurrent artifact"
    assert list(tmp_path.iterdir()) == [target]


def test_destination_rejects_invalid_paths_and_dangling_links(tmp_path):
    link = tmp_path / "old.jsonl"
    link.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError, match="already exists"):
        destination(link)
    assert link.is_symlink()
    for path in [tmp_path / "out.json", tmp_path / "sub/new.ndjson", tmp_path / "-"]:
        with pytest.raises(ValueError):
            destination(path)
