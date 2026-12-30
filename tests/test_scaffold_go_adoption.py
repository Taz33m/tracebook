"""The geseq experiment is optional and uses only previously downloaded modules."""

from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from integrations.scaffold_go.geseq import build, study
from tracebook import SelfTradePolicy
from tracebook.conformance import ConformanceConfig
from tracebook.scaffold.checks import fixtures
from tracebook.scaffold.go import render


def test_trial_reuses_every_generated_go_file_other_than_the_translation():
    generated = render()
    files = build.starter_sources()
    assert files["engine.go"] != generated.pop("engine.go")
    generated.pop("go.mod")
    assert generated.items() <= files.items()
    assert fixtures(extended=True).items() <= files.items()
    assert build.VERSION.encode() in files["go.mod"]
    assert build.REVISION.encode() in files["engine.go"]
    assert build.source_lines(files) == {
        "translation": 174,
        "generated_runtime": 1186,
        "generated_tests": 945,
        "trial_tests": 165,
    }


@pytest.fixture(scope="module")
def starter():
    if os.environ.get("TRACEBOOK_TEST_GESEQ") != "1":
        pytest.skip("set TRACEBOOK_TEST_GESEQ=1 after caching the pinned Go modules")
    with TemporaryDirectory(prefix="tracebook-geseq-") as d:
        yield build.starter(Path(d) / "starter")


def test_process_reports_pinned_native_identity(starter):
    with closing(starter.factory(ConformanceConfig())) as peer:
        assert peer.metadata.name == "geseq/orderbook"
        assert peer.metadata.revision == build.REVISION
        assert peer.metadata.version == build.VERSION
        assert not peer.snapshot().books


def test_source_comparison_fails_on_an_extra_or_changed_native_file(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    for tree in before, after:
        tree.mkdir()
        for name in "go.mod", "go.sum", "orderbook.go":
            (tree / name).write_text(name)
    old = before / "cmd" / "tracebook-adapter"
    old.mkdir(parents=True)
    (old / "main.go").write_text("draft")
    assert build.compare_sources(after, before) == 3
    (old / "extra.go").write_text("unexpected")
    with pytest.raises(ValueError, match="sources differ"):
        build.compare_sources(after, before)
    (old / "extra.go").unlink()
    (before / "orderbook.go").write_text("different")
    with pytest.raises(ValueError, match="sources differ"):
        build.compare_sources(after, before)


@pytest.fixture(scope="module")
def historical():
    if os.environ.get("TRACEBOOK_TEST_GESEQ_DRAFT") != "1":
        pytest.skip("set TRACEBOOK_TEST_GESEQ_DRAFT=1 after caching the archived adapter")
    with TemporaryDirectory(prefix="tracebook-geseq-draft-") as d:
        yield build.historical(Path(d) / "historical")


def test_verified_historical_process_and_source_denominators(historical):
    assert historical.lines == dict(
        translation=865, generated_runtime=0, trial_tests=130, generated_tests=0
    )
    with closing(historical.factory(ConformanceConfig())) as peer:
        assert peer.metadata.name == build.MODULE.removeprefix("github.com/")
        assert peer.metadata.version == build.DRAFT
        assert not peer.snapshot().books


@pytest.mark.parametrize("candidate", ["starter", "historical"])
def test_21_checks_against_each_live_translation(candidate, request):
    result = study.starter_checks(request.getfixturevalue(candidate))
    assert result["default"] == 11 and result["combined"] == 21


@pytest.mark.parametrize("profile", study.PROFILES)
def test_qualify_identical_campaigns_and_fixed_inputs(starter, profile, request):
    modern = study.qualification(starter, profile)
    assert modern["selected_cases"] == ["fifo-lifecycle", "tick-grid", "deep-cancellation"]
    assert modern["candidate_runs"] == 28
    assert modern["generated_events"] == 5000 and len(modern["trace_sha256"]) == 25
    assert modern["covered"] == modern["expected"] == 10
    if profile == "fifo-limit-v1":
        assert modern["campaign_id"] == (
            "sha256:59d70645ff13f12fa4af23af69631714df22ef5f25cd1104b0c1124f98f71f6a"
        )
    if os.environ.get("TRACEBOOK_TEST_GESEQ_DRAFT") == "1":
        assert modern == study.qualification(request.getfixturevalue("historical"), profile)


@pytest.mark.parametrize("candidate", ["starter", "historical"])
def test_precision_limits_are_visible_outside_the_profiles(candidate, request):
    results = study.boundaries(request.getfixturevalue(candidate))
    assert results["coarse-output"]["quantity_decimal_places"] == 0
    actual = {name: row["difference"] for name, row in results.items() if row["difference"]}
    path = "$.observation.outcome.reason"
    refuses = {"path": path, "reference": None, "candidate": "INVALID_ORDER"}
    if candidate == "starter":
        assert actual == {"fractional-tail": dict(refuses, event=1)}
    else:
        assert actual == {
            "subminimum": dict(event=1, path=path, reference="INVALID_ORDER", candidate=None),
            "coarse-output": dict(refuses, event=2),
        }


@pytest.mark.parametrize("candidate", ["starter", "historical"])
def test_one_lot_remains_at_the_front_after_partial_fill_and_amendment(candidate, request):
    from tracebook import OrderSide
    from tracebook.conformance import run_conformance
    from tracebook.events import MarketEvent

    factory = request.getfixturevalue(candidate).factory
    source = 2**64 - 1
    owner = -(2**62) + 3
    symbol = "EUR/Ω"
    events = [
        MarketEvent("new", symbol, source, OrderSide.BUY, price=7.25, quantity=3e-12, owner=owner),
        MarketEvent("new", symbol, 6, OrderSide.BUY, price=7.25, quantity=2e-12),
        MarketEvent("new", symbol, 7, OrderSide.SELL, price=7, quantity=1e-12),
        MarketEvent("reduce", symbol, source, quantity=1e-12),
        MarketEvent("new", symbol, 8, OrderSide.SELL, price=7.75, quantity=3e-12),
        MarketEvent("replace", symbol, source, price=8),
        MarketEvent("new", symbol, source, OrderSide.BUY, price=7.25, quantity=1, owner=45),
    ]
    config = ConformanceConfig(tick_size=0.05)
    with closing(factory(config)) as peer:
        for i, event in enumerate(events, 1):
            observation = peer.apply(event, i)
            assert observation.outcome.status == "applied"
            if i == 4:
                first, second = peer.snapshot().books[0].bids
                assert (first.order_id, first.owner, second.order_id) == (source, owner, 6)
                assert first.remaining_quantity == "0.000000000001"
            if i == 6:
                (trade,) = observation.trades
                assert (trade.buy_order_id, trade.sell_order_id) == (source, 8)
                assert (trade.price, trade.quantity) == ("7.75", "0.000000000001")
        first, second = peer.snapshot().books[0].bids
        assert (first.order_id, second.order_id, second.owner) == (6, source, 45)
    result = run_conformance(events, factory, config=config)
    assert result.conformant, result.divergence


@pytest.mark.parametrize("kind", ["MARKET", "IOC", "FOK"])
def test_untranslated_order_classes_are_adapter_errors_in_the_starter(starter, kind):
    from tracebook.conformance import run_conformance
    from tracebook.events import MarketEvent

    event = MarketEvent.from_mapping(
        dict(op="new", symbol="X", order_id=1, side="BUY", order_type=kind, price=10, quantity=3)
    )
    result = run_conformance([event], starter.factory)
    assert result.operational_failure and result.divergence is not None
    assert f"requires LIMIT, got {kind}" in result.divergence.message


@pytest.mark.parametrize(
    "config",
    [
        ConformanceConfig(matching_algorithm="pro_rata"),
        ConformanceConfig(self_trade_policy=SelfTradePolicy.CANCEL_RESTING),
        ConformanceConfig(self_trade_policy=SelfTradePolicy.CANCEL_INCOMING),
    ],
)
def test_untranslated_matching_policies_fail_at_open(starter, config):
    from tracebook.conformance import AdapterProtocolError

    with pytest.raises(AdapterProtocolError, match="requires FIFO and self-trade policy NONE"):
        starter.factory(config)


def test_historical_check_never_treats_missing_cached_sources_as_the_working_directory(
    tmp_path, monkeypatch
):
    def metadata_only(root, *args):
        if args == ("mod", "verify"):
            return "all modules verified"
        if args[0] == "list":
            return ""
        pytest.fail("loader proceeded without the merged engine")

    monkeypatch.setattr(build, "_go", metadata_only)
    with pytest.raises(ValueError, match="missing geseq source directory"):
        build.historical(tmp_path / "draft")
