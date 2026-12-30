"""Build only the bytes a user receives, with module downloads disabled."""

import os
from pathlib import Path
import re
import shutil
import subprocess  # nosec B404

import pytest

from tracebook import OrderSide
from tracebook.conformance import (
    AdapterProtocolError,
    ConformanceConfig,
    ExternalProcessAdapter,
    ExternalProcessAdapterFactory,
    run_conformance,
    run_qualification,
)
from tracebook.events import MarketEvent, load_market_events
from tracebook.scaffold.go import render


def test_go_project_is_self_contained():
    project = render()
    assert {"go.mod", "engine.go", "engine_test.go", "main.go", "README.md"} <= set(project)
    assert all(Path(name).name == name for name in project)
    assert all(data.decode("utf-8").endswith("\n") for data in project.values())
    assert b"require" not in project["go.mod"]
    project.pop("engine.go")
    assert "engine.go" in render()


def _go(root: Path, *args: str, status: int = 0) -> str:
    command = shutil.which("go")
    if command is None:
        if os.environ.get("TRACEBOOK_TEST_GO_NATIVE") == "1":
            pytest.fail("Go is required for the native trial")
        pytest.skip("Go is required to run the generated module")
    result = subprocess.run(  # nosec B603
        [command, *args],
        cwd=root,
        env={**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOPROXY": "off"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert result.returncode == status, result.stdout
    return result.stdout


def _project(root: Path, *, minimum: tuple[int, ...] = (1, 21)) -> None:
    version = _go(root, "version")
    match = re.search(r"go(\d+)\.(\d+)(?:\.(\d+))?", version)
    if match and tuple(int(p or "0") for p in match.groups()) < minimum:
        message = f"Go {'.'.join(map(str, minimum))} required, found {version.strip()}"
        if os.environ.get("TRACEBOOK_TEST_GO_NATIVE") == "1":
            pytest.fail(message)
        pytest.skip(message)
    for name, data in render().items():
        (root / name).write_bytes(data)


def test_go_module_builds_and_names_each_missing_hook(tmp_path):
    _project(tmp_path)
    _go(tmp_path, "vet", "./...")
    _go(tmp_path, "build", "-o", "adapter", ".")
    _go(tmp_path, "test", "-run", "^TestSupport", "./...")
    output = _go(tmp_path, "test", "./...", status=1)
    for name in ("Identity", "Open", "Submit", "Cancel", "Reduce", "Replace", "Clear", "Snapshot"):
        assert f"FAIL: TestEngineHooks/{name}" in output, output
    assert "engine.go: implement Submit" in output
    assert "FAIL: TestEngineLifecycle" in output
    with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*engine.go.*Name"):
        ExternalProcessAdapter([str(tmp_path / "adapter")], ConformanceConfig())


def test_go_callbacks_that_apply_without_mutation_fail_the_lifecycle(tmp_path):
    _project(tmp_path)
    (tmp_path / "engine.go").write_text(
        """package main

func bind(c Config) Hooks {
    noOp := func(Event) (Result,error) { return Applied(),nil }
    return Hooks{
        Identity: Identity{Name:"no-op", Version:"1", Language:"Go"},
        Open: func() error { return nil },
        Submit:noOp, Cancel:noOp, Reduce:noOp, Replace:noOp, Clear:noOp,
        Snapshot:func() ([]Book,error) { return nil,nil },
    }
}
""",
        encoding="utf-8",
    )
    output = _go(tmp_path, "test", "./...", status=1)
    assert "FAIL: TestEngineHooks" not in output
    assert "FAIL: TestEngineLifecycle" in output
    assert "event 1" in output and "want X with bids" in output


INTEGRATIONS = Path(__file__).resolve().parents[1] / "integrations"
PINNED = INTEGRATIONS / "intrepid_orderbook"
TRIAL = INTEGRATIONS / "scaffold_go"
CRYPTON = TRIAL / "crypton"


def _native(tmp_path_factory, pins, binding, minimum):
    if os.environ.get("TRACEBOOK_TEST_GO_NATIVE") != "1":
        pytest.skip("set TRACEBOOK_TEST_GO_NATIVE=1 after caching the pinned Go modules")
    project = tmp_path_factory.mktemp("native-go")
    _project(project, minimum=minimum)
    # Replace only the binding and dependency graph. Never copy the maintained
    # adapter's own protocol loop, conversion code, or tests.
    for name in ("go.mod", "go.sum"):
        shutil.copyfile(pins / name, project / name)
    shutil.copyfile(binding / "engine.go", project / "engine.go")
    _go(project, "mod", "edit", "-module=example.com/tracebook-adapter")
    if (binding / "native_test.go").exists():
        shutil.copyfile(binding / "native_test.go", project / "native_test.go")
    shutil.copyfile(TRIAL / "benchmark_test.go", project / "benchmark_test.go")
    _go(
        project,
        "test",
        "-mod=readonly",
        "-bench=^BenchmarkObserveReplace$",
        "-benchtime=1x",
        "./...",
    )
    _go(project, "vet", "-mod=readonly", "./...")
    _go(project, "build", "-mod=readonly", "-o", "adapter", ".")
    return ExternalProcessAdapterFactory([str(project / "adapter")])


@pytest.fixture(scope="module")
def native_go(tmp_path_factory):
    return _native(tmp_path_factory, PINNED, TRIAL, (1, 23, 5))


@pytest.fixture(scope="module")
def crypton_go(tmp_path_factory):
    return _native(tmp_path_factory, CRYPTON, CRYPTON, (1, 24))


@pytest.fixture(scope="module", params=("native_go", "crypton_go"))
def binding(request):
    return request.getfixturevalue(request.param)


def test_go_crypton_runs_a_native_partial_fill(crypton_go):
    candidate = crypton_go(ConformanceConfig())
    try:
        assert candidate.metadata.name == "cryptonstudio/crypton-matching-engine"
        assert candidate.metadata.version == "v0.3.11"
        buy = MarketEvent("new", "X", 1, OrderSide.BUY, price=11, quantity=2, owner=9)
        sell = MarketEvent("new", "X", 2, OrderSide.SELL, price=10, quantity=0.75)
        candidate.apply(buy, 1)
        obs = candidate.apply(sell, 2)
        (trade,) = obs.trades
        assert (trade.buy_order_id, trade.sell_order_id, trade.price, trade.quantity) == (
            1,
            2,
            "11",
            "0.75",
        )
        (order,) = candidate.snapshot().books[0].bids
        assert (order.order_id, order.owner, order.remaining_quantity) == (1, 9, "1.25")
    finally:
        candidate.close()


@pytest.mark.parametrize("profile", ["fifo-limit-v1", "fifo-decimal-v1", "fifo-partial-fill-v1"])
def test_go_native_qualification(native_go, profile):
    result = run_qualification(native_go, profile, seed=42, traces=25, events_per_trace=200)
    assert result.qualified, result.to_dict()
    assert result.campaign.candidate_engine.name == "intrepidkarthi/orderbook"
    assert result.campaign.candidate_engine.version == "v0.26.0"


def test_go_native_retains_fok_disagreement(native_go):
    events = load_market_events(PINNED / "regressions/fok-rejection-reduced.jsonl")
    report = run_conformance(events, native_go)
    assert not report.conformant and not report.operational_failure
    assert report.divergence is not None
    assert report.divergence.path == "$.observation.outcome.reason"
    assert report.divergence.reference is None
    assert report.divergence.candidate == "INVALID_ORDER"


def test_go_native_rejects_unsupported_profiles(binding):
    with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*requires FIFO"):
        binding(ConformanceConfig(matching_algorithm="pro_rata"))


def test_go_native_retains_exact_source_ids_and_priority_after_invalid_replace(binding):
    symbol = "A&<😀>\u2028\\u2029B"
    source = 2**64 - 2
    owner = -(2**62) + 1
    order = MarketEvent(
        "new", symbol, source, OrderSide.BUY, price=1.015, quantity=1.25, owner=owner
    )
    peer = MarketEvent("new", symbol, source + 1, OrderSide.BUY, price=1.01, quantity=1.25)
    candidate = binding(ConformanceConfig())
    try:
        assert not candidate.snapshot().books
        candidate.apply(order, 1)
        observation = candidate.apply(peer, 2)
        state = candidate.snapshot()
        assert state.digest() == observation.state_hash
        assert [item.order_id for item in state.books[0].bids] == [source, source + 1]
        first = state.books[0].bids[0]
        assert first.price == "1.01" and first.owner == owner
        # A seven-place quantity cannot be sent to this six-place candidate.
        rejected = candidate.apply(MarketEvent("replace", symbol, source, quantity=1.0000001), 3)
        assert rejected.outcome.reason == "INVALID_REPLACEMENT"
        assert rejected.state_hash == observation.state_hash
        assert candidate.snapshot() == state
        sale = MarketEvent("new", symbol, 1, OrderSide.SELL, price=1, quantity=2)
        crossing = candidate.apply(sale, 4)
        assert [fill.buy_order_id for fill in crossing.trades] == [source, source + 1]
        assert [fill.quantity for fill in crossing.trades] == ["1.25", "0.75"]
    finally:
        candidate.close()


def test_go_native_denies_zero_units_before_removing_resting_orders(binding):
    peer = binding(ConformanceConfig())
    try:
        initial = peer.apply(MarketEvent("new", "X", 1, OrderSide.BUY, price=10, quantity=1), 1)
        for index, (price, quantity) in enumerate([(0.004, 1), (10, 0)], 2):
            response = peer.apply(
                MarketEvent("replace", "X", 1, price=price, quantity=quantity), index
            )
            assert response.outcome.reason == "INVALID_REPLACEMENT"
            assert response.state_hash == initial.state_hash
        bad = peer.apply(MarketEvent("new", "X", 2, OrderSide.SELL, price=0.004, quantity=2), 4)
        assert bad.outcome.reason == "INVALID_ORDER" and bad.state_hash == initial.state_hash
    finally:
        peer.close()


def test_go_native_reports_rounded_away_quantity_as_an_adapter_fault(binding):
    candidate = binding(ConformanceConfig(quantity_decimal_places=0))
    try:
        with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*quantity_decimal_places"):
            candidate.apply(MarketEvent("new", "X", 1, OrderSide.BUY, price=10, quantity=0.4), 1)
    finally:
        candidate.close()


def test_go_native_reduction_checks_the_remaining_size_at_requested_precision(binding):
    candidate = binding(ConformanceConfig(quantity_decimal_places=0))
    try:
        candidate.apply(MarketEvent("new", "X", 1, OrderSide.BUY, price=10, quantity=1.25), 1)
        # A small reduction is valid while the resulting resting order is still reportable.
        first = candidate.apply(MarketEvent("reduce", "X", 1, quantity=0.25), 2)
        assert first.outcome.status == "applied" and first.resting_order_count == 1
        with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*quantity_decimal_places"):
            candidate.apply(MarketEvent("reduce", "X", 1, quantity=0.5), 3)
    finally:
        candidate.close()


def test_doctor_separates_go_bindings_on_crossing_trade_prices(binding, tmp_path):
    from tracebook.scaffold.checks import fixtures
    from tracebook.scaffold.doctor import diagnose
    from tracebook.scaffold.project import publish

    report = diagnose(publish(tmp_path / "go", fixtures()), binding)
    assert not report["errors"] and len(report["checks"]) == 11
    differences = {r["name"]: r["divergence"] for r in report["checks"] if r["status"] != "pass"}
    if report["engine"]["name"] == "intrepidkarthi/orderbook":
        assert report["passed"] == 11 and not differences
    else:
        assert report["engine"]["name"] == "cryptonstudio/crypton-matching-engine"
        assert report["passed"] == 9
        assert set(differences) == {"cross-buy", "cross-replace"}
        for name, event in (("cross-buy", 2), ("cross-replace", 3)):
            diff = differences[name]
            assert (diff["event_index"], diff["path"]) == (event, "$.observation.trades[0].price")
            assert (diff["reference"], diff["candidate"]) == ("100", "101")


@pytest.mark.parametrize(
    "profile,fixture,event,maker,execution",
    [
        ("fifo-limit-v1", "crossing-buy", 14, "100.01", "100.02"),
        ("fifo-decimal-v1", "crossing-replace", 10, "99.99", "100.01"),
        ("fifo-partial-fill-v1", "crossing-buy", 14, "100.01", "100.02"),
    ],
)
def test_crypton_keeps_actual_quote_locked_trade_prices(
    crypton_go, native_go, profile, fixture, event, maker, execution
):
    result = run_qualification(crypton_go, profile, seed=42, traces=25, events_per_trace=200)
    assert not result.qualified
    failure = result.campaign.failure
    assert failure is not None and not failure.original_report.operational_failure
    assert failure.original_report.divergence is not None
    assert failure.original_report.divergence.event_index == event
    reduction = failure.minimization
    assert reduction.one_minimal and not reduction.budget_exhausted
    events = load_market_events(CRYPTON / "regressions" / f"{fixture}.jsonl")
    assert tuple(events) == reduction.events
    for report in (reduction.report, run_conformance(events, crypton_go)):
        assert not report.conformant and not report.operational_failure
        change = report.divergence
        assert change is not None
        assert change.path == "$.observation.trades[0].price"
        assert (change.reference, change.candidate) == (maker, execution)
    # Same scaffold, different matching engine. Keep this native control green.
    assert run_conformance(events, native_go).conformant


def test_native_partial_reduction_and_price_only_replacement_follow_exact_live_lots(binding):
    # At two output places the first remainder reports as 1.25. Using that
    # rounded value on replacement would lose the last 0.004 at the next fill.
    candidate = binding(ConformanceConfig(quantity_decimal_places=2))
    first = 2**64 - 1
    try:
        for index, order in enumerate(
            [
                MarketEvent("new", "X", first, OrderSide.BUY, price=1, quantity=1.776, owner=-99),
                MarketEvent("new", "X", 3, OrderSide.BUY, price=1, quantity=1, owner=9),
                MarketEvent("new", "X", 4, OrderSide.SELL, price=1, quantity=0.4),
                MarketEvent("reduce", "X", first, quantity=0.122),
            ],
            1,
        ):
            assert candidate.apply(order, index).outcome.status == "applied"
        before = candidate.snapshot().books[0].bids
        assert [o.order_id for o in before] == [first, 3]
        assert before[0].remaining_quantity == "1.25"
        candidate.apply(MarketEvent("replace", "X", first, price=1), 5)
        queue = candidate.snapshot().books[0].bids
        assert [o.order_id for o in queue] == [3, first] and queue[1].owner == -99
        sell = MarketEvent("new", "X", 5, OrderSide.SELL, price=1, quantity=1.248)
        observation = candidate.apply(sell, 6)
        assert [t.buy_order_id for t in observation.trades] == [3, first]
        remaining = candidate.snapshot().books[0].bids
        assert len(remaining) == 1 and remaining[0].remaining_quantity == "1.01"
    finally:
        candidate.close()


def test_crypton_checks_numeric_envelope_before_native_replacement(crypton_go):
    candidate = crypton_go(ConformanceConfig())
    try:
        original = MarketEvent(
            "new", "X", 7, OrderSide.BUY, price=10_000_000_000, quantity=1_000_000, owner=5
        )
        initial = candidate.apply(original, 1)
        assert initial.outcome.status == "applied"
        for index, change in enumerate(
            [
                MarketEvent("replace", "X", 7, price=10_000_000_001),
                MarketEvent("replace", "X", 7, quantity=1_000_001),
            ],
            2,
        ):
            refusal = candidate.apply(change, index)
            assert refusal.outcome.reason == "INVALID_REPLACEMENT"
            assert refusal.state_hash == initial.state_hash
        sale = MarketEvent("new", "X", 8, OrderSide.SELL, price=10_000_000_000, quantity=1_000_000)
        (fill,) = candidate.apply(sale, 4).trades
        assert fill.price == "10000000000" and fill.quantity == "1000000"
        assert not candidate.snapshot().books[0].bids
    finally:
        candidate.close()


def test_unsupported_fok_is_a_binding_fault_in_the_limit_only_trial(crypton_go):
    event = load_market_events(PINNED / "regressions/fok-rejection-reduced.jsonl")[0]
    candidate = crypton_go(ConformanceConfig())
    try:
        with pytest.raises(AdapterProtocolError, match="ADAPTER_ERROR.*supports LIMIT only"):
            candidate.apply(event, 1)
    finally:
        candidate.close()


@pytest.mark.parametrize(
    "symbol,lower,near,far,upper",
    [
        ("XY/GBP", 7.01, 7.04, 7.11, 7.33),
        ("Ω-27", 804.5, 804.99, 806.25, 808.05),
    ],
)
@pytest.mark.parametrize("instruction", ["cross-buy", "cross-sell", "cross-replace"])
def test_go_native_prices_on_held_out_symbols_and_multi_level_sweeps(
    binding, symbol, lower, near, far, upper, instruction
):
    # Fresh IDs, quantities, symbols, prices and two maker levels.
    # Place the less competitive level first to expose ordering errors.
    sell = instruction == "cross-sell"
    maker = OrderSide.BUY if sell else OrderSide.SELL
    taker = OrderSide.SELL if sell else OrderSide.BUY
    best, worse = (far, near) if sell else (near, far)
    crossing = lower if sell else upper
    events = [
        MarketEvent("new", symbol, 42, maker, price=worse, quantity=1.5, owner=7),
        MarketEvent("new", symbol, 73, maker, price=best, quantity=0.75, owner=5),
    ]
    if instruction == "cross-replace":
        events.append(MarketEvent("new", symbol, 94, taker, price=lower, quantity=1.25, owner=3))
        events.append(MarketEvent("replace", symbol, 94, price=upper))
    else:
        events.append(MarketEvent("new", symbol, 94, taker, price=crossing, quantity=1.25, owner=3))

    peer = binding(ConformanceConfig())
    try:
        for index, event in enumerate(events, 1):
            obs = peer.apply(event, index)
            assert obs.outcome.status == "applied"
            if index < len(events):
                assert not obs.trades
        crypton_buy = not sell and peer.metadata.name == "cryptonstudio/crypton-matching-engine"
        expected = [str(upper)] * 2 if crypton_buy else [str(best), str(worse)]
        assert [trade.price for trade in obs.trades] == expected
        assert [trade.quantity for trade in obs.trades] == ["0.75", "0.5"]
        assert [t.buy_order_id if sell else t.sell_order_id for t in obs.trades] == [73, 42]
        (book,) = peer.snapshot().books
        (row,) = book.bids if sell else book.asks
        assert (row.order_id, row.price, row.remaining_quantity) == (42, str(worse), "1")
    finally:
        peer.close()


def test_crypton_guide_matches_the_focused_diagnosis(tmp_path, crypton_go):
    from tracebook.scaffold.checks import fixtures
    from tracebook.scaffold.doctor import diagnose, render as summary
    from tracebook.scaffold.project import publish

    project = publish(tmp_path / "go", fixtures())
    report = diagnose(project, crypton_go, only=("cross-buy",))
    assert (report["passed"], report["different"], report["errors"]) == (0, 1, 0)
    guide = (INTEGRATIONS.parent / "docs/scaffold-go-trials.md").read_text(encoding="utf-8")
    assert f"```text\n{summary(report)}\n```" in guide
