"""Optional Cargo checks for a generated project independent of its source tree."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tracebook.conformance import (
    AdapterProtocolError,
    BookState,
    ConformanceConfig,
    ExternalProcessAdapter,
    ExternalProcessAdapterFactory,
    run_conformance,
)
from tracebook.conformance.model import PinnedCandidateIdentity
from tracebook.events import MarketEvent, load_market_events
from tracebook.scaffold.rust import render

ROOT = Path(__file__).resolve().parents[1]
MATCHER = ROOT / "integrations/gocronx_matcher"
TRANSLATION = ROOT / "integrations/scaffold_rust/engine.rs"
FIXTURES = ROOT / "src/tracebook/conformance/fixtures/v2"


pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_RUST") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_RUST=1 to run the native build",
)

HELLO = {"type": "hello", "protocol": "tracebook.conformance", "protocol_version": 1}


@pytest.fixture(scope="module", autouse=True)
def cargo_cache():
    # All copies use the same dependencies. Avoid compiling and retaining a
    # complete dependency tree in each of pytest's temporary project roots.
    with tempfile.TemporaryDirectory(prefix="rust-scaffold-") as target:
        defaults = {
            "CARGO_TARGET_DIR": target,
            "CARGO_PROFILE_DEV_DEBUG": "0",
            "CARGO_PROFILE_TEST_DEBUG": "0",
            "CARGO_INCREMENTAL": "0",
        }
        with pytest.MonkeyPatch.context() as env:
            env.delenv("TRACEBOOK_CANDIDATE_REVISION", raising=False)
            env.delenv("TRACEBOOK_CANDIDATE_SNAPSHOT", raising=False)
            for name, value in defaults.items():
                if name not in os.environ:
                    env.setenv(name, value)
            yield


def write_project(root):
    for relative, content in render().items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def build(project):
    result = subprocess.run(
        ["cargo", "build", "--locked", "--message-format=json-render-diagnostics"],
        cwd=project,
        timeout=180,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    # Keep the requested build even if another trial shares our target dir.
    (binary,) = (
        item["executable"]
        for item in map(json.loads, result.stdout.splitlines())
        if item.get("executable") and item["target"]["name"] == "tracebook-adapter"
    )
    return shutil.copy2(binary, project / "candidate")


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return write_project(tmp_path_factory.mktemp("rust trial"))


@pytest.fixture(scope="module")
def binary(project):
    return build(project)


def session(binary, *frames, expected_exit=2):
    proc = subprocess.run(
        [binary],
        input="".join(json.dumps(frame) + "\n" for frame in frames),
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert proc.returncode == expected_exit, proc
    return [json.loads(line) for line in proc.stdout.splitlines()]


def test_shared_server_checks_protocol_before_native_code(binary):
    (error,) = session(binary, dict(HELLO, protocol_version=2))
    assert error["code"] == "PROTOCOL_ERROR"
    ready, error = session(binary, HELLO, {"type": "finish", "event_count": 2})
    assert ready["type"] == "ready" and ready["engine"]["language"] == "Rust"
    assert error["code"] == "PROTOCOL_ERROR"


def test_unfinished_project_never_observes_success(binary):
    ready, error = session(
        binary, HELLO, {"type": "event", "index": 1, "event": {"op": "clear", "symbol": "A"}}
    )
    assert ready["type"] == "ready"
    assert error["type"] == "error"
    assert error["code"] == "ADAPTER_ERROR"


@pytest.mark.parametrize(
    "config",
    [
        {"tick_size": "0"},
        {"quantity_decimal_places": 19},
        {"self_trade_policy": "CANCEL_RESTING"},
        {"matching_algorithm": "pro_rata"},
    ],
)
def test_unsupported_config_fails_before_ready(binary, config):
    (error,) = session(binary, dict(HELLO, config=config))
    assert error["code"] == "PROTOCOL_ERROR"
    assert next(iter(config)) in error["message"]


@pytest.mark.parametrize(
    "fields,problem",
    [
        ({"op": "new", "order_type": "MARKET"}, "MARKET"),
        ({"op": "new"}, "side"),
        ({"op": "cancel", "order_id": 2**64}, "order_id"),
        ({"op": "reduce", "quantity": 1e-13}, "quantity"),
        ({"op": "replace"}, "price or quantity"),
        ({"op": "bogus"}, "operation"),
    ],
)
def test_bad_commands_stop_before_submission(binary, fields, problem):
    event = {"symbol": "XYZ", "order_id": 1, **fields}
    _, error = session(binary, HELLO, {"type": "event", "index": 1, "event": event})
    assert error["code"] == "ADAPTER_ERROR"
    assert problem in error["message"]


def test_generated_checks_pin_each_missing_hook(project):
    result = subprocess.run(
        ["cargo", "test", "--locked", "--no-fail-fast"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode != 0, "an unfinished adapter cannot pass its own tests"
    assert "test result: ok." in result.stdout, result
    assert "set NAME in src/engine.rs" in result.stdout
    for hook in ("submit", "snapshot", "cancel", "reduce", "replace", "clear"):
        assert f"implement Book::{hook} in src/engine.rs" in result.stdout, result


@pytest.mark.parametrize(
    "fields,hook",
    [
        ({"op": "new", "side": "BUY", "price": 1, "quantity": 2}, "submit"),
        ({"op": "cancel"}, "cancel"),
        ({"op": "reduce", "quantity": 1}, "reduce"),
        ({"op": "replace", "price": 2}, "replace"),
        ({"op": "clear"}, "clear"),
    ],
)
def test_each_first_event_routes_to_its_specific_hook(binary, fields, hook):
    event = {"symbol": "ABC", "order_id": 1, **fields}
    _, error = session(binary, HELLO, {"type": "event", "index": 1, "event": event})
    assert error["code"] == "ADAPTER_ERROR"
    assert f'event 1 {fields["op"]} "ABC"' in error["message"]
    assert f"implement Book::{hook} in src/engine.rs" in error["message"]


def engine_project(root, pin, integration, translation):
    """Only supply the native engine, its upstream pin and a starting dependency lock."""
    write_project(root)
    manifest = root / "Cargo.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("[dependencies]", f"[dependencies]\n{pin}"),
        encoding="utf-8",
    )
    shutil.copyfile(integration / "Cargo.lock", root / "Cargo.lock")
    shutil.copyfile(translation, root / "src/engine.rs")
    return root


def matcher_project(root):
    source = (MATCHER / "Cargo.toml").read_text(encoding="utf-8")
    (pin,) = [line for line in source.splitlines() if line.startswith("matcher = ")]
    return engine_project(root, pin, MATCHER, TRANSLATION)


@pytest.fixture(scope="module")
def matcher(tmp_path_factory):
    root = matcher_project(tmp_path_factory.mktemp("rust with matcher"))
    # Cargo reconciles the copied lock with the generated root package.
    subprocess.run(["cargo", "test"], cwd=root, check=True, timeout=180)
    return build(root)


@pytest.mark.parametrize("case", ["fifo-lifecycle", "tick-grid", "deep-cancellation"])
def test_completed_scaffold_runs_real_matcher(matcher, case):
    events = load_market_events(FIXTURES / f"{case}.jsonl")
    report = run_conformance(events, ExternalProcessAdapterFactory([str(matcher)]))
    assert report.conformant, report.divergence
    assert report.compared_events == len(events)
    assert report.candidate_engine.version == "b8d48356c8a2"


def check_broken_hook(root, before, after, message):
    matcher_project(root)
    hook = root / "src/engine.rs"
    code = hook.read_text(encoding="utf-8")
    assert code.count(before) == 1
    hook.write_text(code.replace(before, after), encoding="utf-8")
    native = subprocess.run(
        ["cargo", "test", "--test", "native"],
        cwd=root,
        timeout=180,
        capture_output=True,
        text=True,
    )
    assert native.returncode != 0
    assert message in native.stdout, native


def test_setting_remainder_to_decrement_is_detected(tmp_path):
    check_broken_hook(
        tmp_path, "Some(Quantity(left))", "Some(Quantity(by))", "Book::reduce takes a decrement"
    )


def test_wrong_fill_ids_fail_both_generated_tests_and_live_comparison(tmp_path):
    check_broken_hook(
        tmp_path,
        "trade.buy_id.get()",
        "trade.sell_id.get()",
        "Book::submit must report maker price and source IDs",
    )
    broken = build(tmp_path)
    events = load_market_events(FIXTURES / "fifo-lifecycle.jsonl")
    report = run_conformance(events, ExternalProcessAdapterFactory([str(broken)]))
    assert not report.operational_failure
    assert report.divergence.event_index == 5
    assert report.divergence.path == "$.observation.trades[0].buy_order_id"
    assert (report.divergence.reference, report.divergence.candidate) == (2, 3)


def test_cancel_before_replacement_validation_is_detected(tmp_path):
    check_broken_hook(
        tmp_path,
        "lifecycle::cancel_and_new(self, change, at,",
        """if change.ticks == Some(0) {
             self.native.cancel(change.id);
             return Ok(Execution::Rejected(Reason::InvalidReplacement, "zero".into()));
           }
           lifecycle::cancel_and_new(self, change, at,""",
        "Book::replace must validate before canceling the old order",
    )


def test_unknown_lifecycle_exposes_unexpected_native_mutation(tmp_path):
    check_broken_hook(
        tmp_path,
        "if !self.native.cancel(id) {",
        """if !self.native.cancel(id) {
            self.submit(Limit { id, side: Side::Buy, ticks: 10, lots: 20, owner: 7 }, _at)?;""",
        "inactive cancellation created an order",
    )
    broken = build(tmp_path)
    report = run_conformance(
        [MarketEvent("cancel", "FRESH", 1)], ExternalProcessAdapterFactory([str(broken)])
    )
    assert not report.operational_failure
    assert report.divergence.event_index == 1
    assert report.divergence.category == "book_state"


def test_empty_symbols_follow_native_lifecycle(matcher):
    events = [
        MarketEvent("cancel", "ABSENT", 1),
        MarketEvent("replace", "ABSENT", 1, price=3),
        MarketEvent("reduce", "ABSENT", 1, quantity=1),
        MarketEvent("clear", "Z"),
        MarketEvent("new", "A", 1, side="BUY", price=0.004, quantity=1),
    ]
    report = run_conformance(events, ExternalProcessAdapterFactory([str(matcher)]))
    assert report.conformant, report.divergence


def snapshots(binary, events, **config):
    frames = [dict(HELLO, config=config)]
    for index, event in enumerate(events, 1):
        frames.append({"type": "event", "index": index, "event": event})
        frames.append({"type": "snapshot", "index": index})
    frames.append({"type": "finish", "event_count": len(events)})
    ready, *pairs, end = session(binary, *frames, expected_exit=0)
    assert ready["type"] == "ready"
    assert end == {"type": "complete", "event_count": len(events)}
    assert len(pairs) == 2 * len(events)
    result = []
    for i in range(len(events)):
        observation, snapshot = pairs[i * 2 : i * 2 + 2]
        assert observation["type"] == "observation" and snapshot["type"] == "snapshot"
        state = BookState.from_dict(snapshot["state"])
        assert observation["index"] == snapshot["index"] == i + 1
        assert observation["state_hash"] == state.digest()
        assert observation["resting_order_count"] == state.order_count
        result.append((observation, state))
    return result


def test_real_snapshots_hash_unicode_and_large_ids_without_cross_symbol_leaks(matcher):
    order = {
        "op": "new",
        "symbol": "銘柄",
        "order_id": 2**64 - 1,
        "side": "BUY",
        "price": 1.015,
        "quantity": 1e-12,
        "owner": 2**63 - 1,
    }
    results = snapshots(
        matcher,
        [
            order,
            dict(order, symbol="ABC", side="SELL", owner=-1),
            dict(order, owner=17),
            {"op": "clear", "symbol": "ABC"},
        ],
    )
    assert results[2][0]["outcome"]["reason"] == "DUPLICATE_ORDER_ID"
    abc, remaining = results[-1][1].books
    assert abc.symbol == "ABC" and not abc.asks
    assert remaining.symbol == "銘柄"
    (bid,) = remaining.bids
    assert (bid.order_id, bid.owner) == (2**64 - 1, 2**63 - 1)
    assert (bid.price, bid.remaining_quantity) == ("1.01", "0.000000000001")


def test_output_rounding_does_not_quantize_real_engine_inputs(matcher):
    buy = {
        "op": "new",
        "symbol": "A",
        "order_id": 1,
        "side": "BUY",
        "price": 1.375,
        "quantity": 2.5,
    }
    sell = dict(buy, order_id=2, side="SELL", quantity=3.6)
    (_, rested), (cross, remaining) = snapshots(
        matcher, [buy, sell], quantity_decimal_places=0, tick_size="0.25"
    )
    assert rested.books[0].bids[0].remaining_quantity == "2"
    (trade,) = cross["trades"]
    assert (trade["price"], trade["quantity"]) == ("1.5", "2")
    # 3.6 - 2.5 = 1.1. Rounding before native submission would leave 4 - 2 = 2.
    assert remaining.books[0].asks[0].remaining_quantity == "1"


@pytest.mark.parametrize("cross", [False, True])
def test_positive_native_results_never_become_wire_zero(matcher, cross):
    hello = dict(HELLO, config={"quantity_decimal_places": 0})
    event = {"op": "new", "symbol": "X", "order_id": 1, "side": "BUY", "price": 2, "quantity": 0.5}
    frames = [hello]
    if cross:
        maker = dict(event, order_id=2, side="SELL", quantity=2)
        frames.append({"type": "event", "index": 1, "event": maker})
    index = len(frames)
    frames.append({"type": "event", "index": index, "event": event})
    *previous, error = session(matcher, *frames)
    assert len(previous) == index
    assert error["code"] == "ADAPTER_ERROR"
    assert f"event {index} new" in error["message"]
    assert "quantity_decimal_places=0" in error["message"]
    expected_location = "fill[0]" if cross else "resting order 1"
    assert expected_location in error["message"]


def assert_starter_contract(factory, tmp_path):
    from tracebook.scaffold.checks import fixtures
    from tracebook.scaffold.doctor import diagnose
    from tracebook.scaffold.project import publish

    folder = publish(tmp_path / "rust", fixtures(extended=True))
    for extended, count in ((False, 11), (True, 21)):
        report = diagnose(folder, factory, extended=extended)
        assert report["passed"] == len(report["checks"]) == count, report


def test_doctor_passes_real_rust_matcher_including_tick_grid(matcher, tmp_path):
    assert_starter_contract(ExternalProcessAdapterFactory([str(matcher)]), tmp_path)


@pytest.mark.parametrize("snapshot", [None, "", "sha256:abc"])
def test_incomplete_source_binding_cannot_start_a_session(tmp_path, monkeypatch, snapshot):
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_REVISION", "build-revision")
    if snapshot is not None:
        monkeypatch.setenv("TRACEBOOK_CANDIDATE_SNAPSHOT", snapshot)
    binary = build(write_project(tmp_path))
    proc = subprocess.run(
        [binary], input=json.dumps(HELLO) + "\n", text=True, capture_output=True, timeout=5
    )
    assert proc.returncode == 2
    assert not proc.stdout
    assert "rebuild with both TRACEBOOK_CANDIDATE_REVISION" in proc.stderr


def test_cargo_binds_pins_at_build_time_and_invalidates_stale_metadata(tmp_path, monkeypatch):
    root = write_project(tmp_path)
    snapshot = "sha256:" + "a" * 64
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_REVISION", "build-A")
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_SNAPSHOT", snapshot)
    built = build(root)
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_REVISION", "build-B")
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_SNAPSHOT", "sha256:" + "b" * 64)
    complete = {"type": "finish", "event_count": 0}
    first, _ = session(built, HELLO, complete, expected_exit=0)
    assert first["engine"]["revision"] == "build-A"
    assert first["engine"]["snapshot_id"] == snapshot
    second, _ = session(build(root), HELLO, complete, expected_exit=0)
    assert second["engine"]["revision"] == "build-B"
    assert second["engine"]["snapshot_id"] == "sha256:" + "b" * 64
    monkeypatch.delenv("TRACEBOOK_CANDIDATE_REVISION")
    monkeypatch.delenv("TRACEBOOK_CANDIDATE_SNAPSHOT")
    ordinary, _ = session(build(root), HELLO, complete, expected_exit=0)
    assert set(ordinary["engine"]) == {"name", "version", "language"}


def test_host_rejects_stale_rust_identity_before_any_native_hook(tmp_path, monkeypatch):
    snapshot = "sha256:" + "a" * 64
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_REVISION", "source-A")
    monkeypatch.setenv("TRACEBOOK_CANDIDATE_SNAPSHOT", snapshot)
    binary = build(write_project(tmp_path))
    expected = {"name": "unfinished-engine", "revision": "source-A", "snapshot_id": snapshot}
    config = ConformanceConfig()
    valid = ExternalProcessAdapter(
        [str(binary)], config, expected_identity=PinnedCandidateIdentity(**expected)
    )
    valid.close()
    for key, incorrect in [
        ("name", "different-engine"),
        ("revision", "source-B"),
        ("snapshot_id", "sha256:" + "b" * 64),
    ]:
        stale = PinnedCandidateIdentity(**{**expected, key: incorrect})
        with pytest.raises(AdapterProtocolError, match=f"candidate {key} does not match"):
            ExternalProcessAdapter([str(binary)], config, expected_identity=stale)


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_ORDERBOOK") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_ORDERBOOK=1 to include orderbook-rs",
)
def test_second_native_translation_uses_identical_rust_hooks(tmp_path):
    root = engine_project(
        tmp_path,
        'orderbook-rs = "=0.12.0"\npricelevel = "=0.9.1"',
        ROOT / "integrations/orderbook_rs",
        TRANSLATION.with_name("orderbook.rs"),
    )
    subprocess.run(["cargo", "test"], cwd=root, check=True, timeout=300)
    factory = ExternalProcessAdapterFactory([str(build(root))])
    assert_starter_contract(factory, tmp_path)
    for case in ("fifo-lifecycle", "tick-grid", "deep-cancellation"):
        events = load_market_events(FIXTURES / f"{case}.jsonl")
        report = run_conformance(events, factory)
        assert report.conformant, report.divergence
        assert report.candidate_engine.version == "0.12.0"


def test_cancel_with_native_fills_cannot_silently_continue_replacement(tmp_path):
    check_broken_hook(
        tmp_path,
        "self.owners.remove(&id);",
        """self.owners.remove(&id);
        if id > 0 {
            return Ok(Execution::Applied(vec![Fill {
                buy_id: id, sell_id: 99, ticks: 100, lots: 1
            }]));
        }""",
        "unexpected fills while cancelling for replacement",
    )
    broken = build(tmp_path)
    events = load_market_events(FIXTURES / "fifo-lifecycle.jsonl")
    report = run_conformance(events, ExternalProcessAdapterFactory([str(broken)]))
    assert report.operational_failure
    assert report.divergence.event_index == 4
    assert "unexpected fills while cancelling for replacement" in report.divergence.message


def test_staged_replace_preserves_the_exact_book_on_late_failure(tmp_path):
    root = matcher_project(tmp_path)
    engine = root / "src/engine.rs"
    body = engine.read_text()
    marker = "let incoming = Order::limit"
    assert body.count(marker) == 1
    engine.write_text(
        body.replace(
            marker,
            """
        if order.ticks == 18 {
            return Ok(Execution::Rejected(Reason::InvalidOrder, "native validation".into()));
        }
        if order.ticks == 19 {
            return Err("native failure".into());
        }
        """ + marker,
        )
    )
    (root / "tests/staging.rs").write_text("""
use tracebook_adapter::{At, Change, Execution, Limit, Reason, Side, engine::Book};
#[test]
fn cannot_cancel_live_queue_during_failed_replace() {
    let mut book=Book::open("ABC").unwrap();
    let at=At { index: 1, timestamp_ns: None };
    for id in [1,2] {
        let order=Limit { id, owner:id as i64+8, ticks:10, lots:3, side:Side::Buy };
        assert_eq!(book.submit(order,at).unwrap(),Execution::Applied(vec![]));
    }
    let original=book.snapshot().unwrap();
    let change=|price|Change { id:1, ticks:Some(price), lots:None };
    let result=book.replace(change(18),at);
    assert!(matches!(result, Ok(Execution::Rejected(Reason::InvalidReplacement,_))));
    assert_eq!(book.snapshot().unwrap(),original);
    assert_eq!(book.replace(change(19),at).unwrap_err(),"native failure");
    assert_eq!(book.snapshot().unwrap(),original);
    assert!(matches!(book.replace(change(11),at),Ok(Execution::Applied(_))));
    let updated=book.snapshot().unwrap();
    assert_eq!(updated.len(),2);
    assert!(updated.contains(&Limit { ticks:11, ..original[0] }));
    assert!(updated.contains(&original[1]));
}
""")
    subprocess.run(["cargo", "test", "--test", "staging"], cwd=root, check=True, timeout=180)
