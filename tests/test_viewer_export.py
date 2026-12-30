import json
import sys
from dataclasses import replace
from pathlib import Path

from tracebook.conformance import ConformanceConfig, ReferenceEngineAdapter
from tracebook.conformance.cli import main
from tracebook.conformance.compare import run_conformance
from tracebook.conformance.replay import render_window
from tracebook.events import MarketEvent

ROOT = Path(__file__).resolve().parents[1]


def test_window_exact_ids_and_distinct_paths(tmp_path):
    src = tmp_path / "orders.jsonl"
    out = tmp_path / "out.json"
    base = 2**53 + 1
    orders = [
        dict(op="new", symbol="X", side="BUY", order_id=i + base, price=10, quantity=1)
        for i in range(9)
    ]
    orders.append(dict(orders[0], order_id=base + 9, side="SELL", quantity=9))
    src.write_text("".join(json.dumps(o) + "\n" for o in orders))
    cmd = ["--candidate", sys.executable, str(ROOT / "examples/conformance_adapter.py")]
    assert main(["run", str(src), "--replay-output", str(out), *cmd]) == 0
    data = json.loads(out.read_text())
    assert str(tmp_path) not in out.read_text()
    assert data["failure"] is None and data["compared"] == 10
    assert [f["reference"]["index"] for f in data["frames"]] == list(range(3, 11))
    last = data["frames"][-1]
    assert last["candidate"]["trades"][0]["buy_order_id"] == str(base)
    assert last["event"]["order_id"] == str(base + 9)
    assert main(["run", str(src), "--output", str(out), "--replay-output", str(out), *cmd]) == 2
    assert json.loads(out.read_text()) == data


def test_reordering_requires_identical_fills_including_multiplicity():
    class Reversed(ReferenceEngineAdapter):
        def apply(self, event, index):
            obs = super().apply(event, index)
            return replace(obs, trades=obs.trades[::-1])

    orders = [
        MarketEvent.from_mapping(json.loads(line))
        for line in (ROOT / "integrations/orderbook_rs/regressions/flash-issue-88-reduced.jsonl")
        .read_text()
        .splitlines()
    ]
    steps = []
    report = run_conformance(orders, Reversed, ConformanceConfig(), on_step=steps.append)
    data = render_window(report, steps)
    assert data["failure"]["index"] == 4
    assert [f["reordered"] for f in data["frames"]] == [False, False, False, True]
    last = steps[-1]
    duplicate = replace(last.candidate, trades=last.candidate.trades[:1] * 2)
    assert not render_window(report, [last._replace(candidate=duplicate)])["frames"][0]["reordered"]


def test_window_localizes_exact_snapshot_identifiers_without_dumping_the_book():
    class ChangedId(ReferenceEngineAdapter):
        def snapshot(self):
            state = super().snapshot()
            book = state.books[0]
            changed = replace(book.bids[0], order_id=book.bids[0].order_id + 1)
            return replace(state, books=(replace(book, bids=(changed,)),))

    order_id = 2**53 + 1
    order = MarketEvent.from_mapping(
        dict(op="new", symbol="X", side="BUY", order_id=order_id, price=4, quantity=1)
    )
    steps = []
    report = run_conformance([order], ChangedId, on_step=steps.append)
    failure = render_window(report, steps)["failure"]
    assert failure["path"] == "$.state.books[0].bids[0].order_id"
    assert failure["values"] == [str(order_id), str(order_id + 1)]


def test_window_identifies_adapter_shutdown_without_disclosing_exception_text():
    class Broken(ReferenceEngineAdapter):
        def close(self):
            raise RuntimeError("private adapter path")

    report = run_conformance([], Broken)
    data = render_window(report, [])
    assert data["failure"]["kind"] == "adapter_close_error"
    assert "private adapter path" not in json.dumps(data)
