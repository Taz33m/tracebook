import json
import sys
from pathlib import Path

import pytest
from tests.fixtures.faulty_book_replay_adapter import FaultyBookReplayAdapter

from tracebook.book_replay import (
    BOOK_REPLAY_CAPABILITIES,
    BookReplayError,
    BookReplayEvent,
    ReferenceBookReplayAdapter,
    generate_book_replay_trace,
    measure_book_replay_coverage,
    minimize_book_replay_failure,
    run_book_replay_campaign,
)
from tracebook.book_replay.cli import main
from tracebook.book_replay.model import trace_sha256

ROOT = Path(__file__).parents[1]
FAULTY_ADAPTER = ROOT / "tests" / "fixtures" / "faulty_book_replay_adapter.py"


class _ReorderingAdapter(FaultyBookReplayAdapter):
    def __init__(self, config):
        super().__init__(config, engine_name="reordering-test-adapter")


def test_side_only_update_does_not_claim_price_relocation_coverage():
    add = BookReplayEvent("add", "TEST", 1, "BUY", "100", "1")
    side_change = BookReplayEvent("update", "TEST", 1, "SELL", "100", "1")
    price_change = BookReplayEvent("update", "TEST", 1, "SELL", "101", "1")
    assert "price-relocation" not in measure_book_replay_coverage([[add, side_change]]).covered
    assert "price-relocation" in measure_book_replay_coverage([[add, price_change]]).covered


def test_generator_is_deterministic_and_scaffold_covers_every_capability():
    first = generate_book_replay_trace(123, 40)
    repeated = generate_book_replay_trace(123, 40)
    different = generate_book_replay_trace(124, 40)

    assert first == repeated
    assert first != different
    assert len(first) == 40
    assert trace_sha256(first) == (
        "4199853cf0496a08beb964283932a6880bd23e534a5e1f72952a4d2d616d0fad"
    )
    assert trace_sha256(first[:18]) == (
        "25180672acc45a7487cf3f87abcdf9db5426bdefa82a0d2a00efb259581e41ee"
    )
    coverage = measure_book_replay_coverage([first[:18]])
    assert coverage.complete is True
    assert coverage.covered == BOOK_REPLAY_CAPABILITIES


def test_reference_campaign_is_reproducible_and_complete():
    result = run_book_replay_campaign(
        ReferenceBookReplayAdapter,
        seed=20260831,
        traces=3,
        events_per_trace=60,
    )

    assert result.conformant is True
    assert result.campaign_id == (
        "sha256:ae989f8ddd45385471c3e6b4b7736ec89410947bd028aadfc1c46f9e294aa876"
    )
    assert result.coverage.complete is True
    assert result.failure_id is None
    assert [trace.seed for trace in result.traces] == [
        10864503699890266417,
        10644828502866079881,
        3445208458078199137,
    ]


def test_minimizer_produces_one_minimal_priority_failure():
    events = generate_book_replay_trace(123, 40)

    result = minimize_book_replay_failure(events, _ReorderingAdapter)

    assert [event.to_dict() for event in result.events] == [
        {
            "op": "add",
            "symbol": "TEST",
            "order_id": 1,
            "side": "BUY",
            "price": "100",
            "quantity": "2",
        },
        {
            "op": "add",
            "symbol": "TEST",
            "order_id": 2,
            "side": "BUY",
            "price": "100",
            "quantity": "3",
        },
        {
            "op": "update",
            "symbol": "TEST",
            "order_id": 1,
            "side": "BUY",
            "price": "100",
            "quantity": "4",
        },
    ]
    assert result.target_category == "book_state"
    assert result.one_minimal is True
    assert result.budget_exhausted is False
    assert result.report.divergence is not None
    assert result.report.divergence.event_index == 3


def test_minimizer_reports_an_exhausted_budget_without_claiming_minimality():
    result = minimize_book_replay_failure(
        generate_book_replay_trace(123, 18),
        _ReorderingAdapter,
        max_runs=1,
    )

    assert result.runs == 1
    assert result.one_minimal is False
    assert result.budget_exhausted is True
    assert len(result.events) == 3


def test_faulty_campaign_stops_and_minimizes_first_divergence():
    result = run_book_replay_campaign(
        _ReorderingAdapter,
        seed=20260831,
        traces=10,
        events_per_trace=100,
    )

    assert result.conformant is False
    assert result.failure is not None
    assert len(result.traces) == 1
    assert result.traces[0].report.compared_events == 3
    assert len(result.failure.minimization.events) == 3
    assert result.failure.minimization.one_minimal is True
    assert result.failure_id == "failure-dfe5c23848b63211b655"
    assert trace_sha256(result.failure.minimization.events) == (
        "d9eeb771c7c469c0762c67be7dc76a63a09f36d46c1dd2cda1dbb3cbb47c0b29"
    )
    assert result.coverage.covered == (
        "l3-add",
        "same-level-fifo",
        "same-level-upsize",
    )


def test_cli_campaign_writes_report_and_reduced_trace(tmp_path):
    report_path = tmp_path / "campaign.json"
    reduced_path = tmp_path / "reduced.jsonl"

    exit_code = main(
        [
            "campaign",
            "--output",
            str(report_path),
            "--reduced-events-output",
            str(reduced_path),
            "--seed",
            "20260831",
            "--traces",
            "10",
            "--events-per-trace",
            "100",
            "--candidate-cmd",
            f"{sys.executable} {FAULTY_ADAPTER}",
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    reduced = [
        BookReplayEvent.from_mapping(json.loads(line))
        for line in reduced_path.read_text(encoding="utf-8").splitlines()
    ]
    assert exit_code == 1
    assert report["artifact_type"] == "tracebook.book-replay.campaign"
    assert report["conformant"] is False
    assert report["failure"]["minimized_event_count"] == 3
    assert len(reduced) == 3


def test_cli_minimize_writes_a_semantic_failure_artifact(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    report_path = tmp_path / "minimization.json"
    reduced_path = tmp_path / "reduced.jsonl"
    trace_path.write_text(
        "".join(
            json.dumps(event.to_dict(), sort_keys=True) + "\n"
            for event in generate_book_replay_trace(123, 18)
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "minimize",
            str(trace_path),
            "--events-output",
            str(reduced_path),
            "--output",
            str(report_path),
            "--candidate-cmd",
            f"{sys.executable} {FAULTY_ADAPTER}",
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert exit_code == 1
    assert report["artifact_type"] == "tracebook.book-replay.minimization"
    assert report["target_category"] == "book_state"
    assert report["minimized_event_count"] == 3
    assert report["one_minimal"] is True
    assert len(reduced_path.read_text(encoding="utf-8").splitlines()) == 3


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("seed", -1, "seed must be an integer"),
        ("traces", 0, "traces must be a positive integer"),
        ("events_per_trace", 0, "events_per_trace must be a positive integer"),
        ("max_minimize_runs", 0, "max_minimize_runs must be a positive integer"),
    ],
)
def test_campaign_rejects_invalid_bounds(keyword, value, message):
    arguments = {keyword: value}
    with pytest.raises(BookReplayError, match=message):
        run_book_replay_campaign(ReferenceBookReplayAdapter, **arguments)


def test_minimizer_keeps_original_l3_outcome():
    from dataclasses import replace
    from tracebook.book_replay.model import Outcome

    marker = BookReplayEvent("add", "TEST", 1, "BUY", "99", "1")
    target = BookReplayEvent("add", "TEST", 2, "BUY", "100", "1")

    class Adapter(ReferenceBookReplayAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            if event == target:
                return replace(
                    observation,
                    outcome=Outcome("rejected", "WRONG_SIDE" if index == 2 else "BAD_PRICE"),
                )
            return observation

    result = minimize_book_replay_failure([marker, target], Adapter)
    assert result.events == (marker, target)
    assert result.report.divergence.candidate == "WRONG_SIDE"


def test_campaign_refuses_different_failure_on_replay():
    from dataclasses import replace
    from tracebook.book_replay.model import Outcome

    calls = 0

    class Adapter(ReferenceBookReplayAdapter):
        def __init__(self, config):
            super().__init__(config)
            nonlocal calls
            calls += 1
            self.reason = "WRONG_SIDE" if calls == 1 else "BAD_PRICE"

        def apply(self, event, index):
            return replace(super().apply(event, index), outcome=Outcome("rejected", self.reason))

    with pytest.raises(BookReplayError, match="changed the original divergence"):
        run_book_replay_campaign(Adapter, traces=1, events_per_trace=5)
    assert calls == 2


def test_replay_and_generation_ignore_decimal_precision_exponents_and_traps():
    from decimal import Inexact, Subnormal, localcontext

    from tracebook.book_replay import BookReplayConfig, SimulatedFill

    with localcontext() as context:
        context.prec = 1
        context.Emax = 2
        context.Emin = -2
        context.traps[Inexact] = context.traps[Subnormal] = True
        events = generate_book_replay_trace(123, 200)
        assert trace_sha256(events) == (
            "19caa0e31e0a6d57a2fe2db751f58cfe10f50d06e33c3bc466c17089bb109a33"
        )
        adapter = ReferenceBookReplayAdapter(BookReplayConfig())
        adapter.apply(BookReplayEvent("add", "TEST", 1, "BUY", "10", "0.00001"), 1)
        adapter.apply(BookReplayEvent("add", "TEST", 2, "BUY", "10", "100000"), 2)
        observation = adapter.apply(
            BookReplayEvent("probe", "TEST", None, "SELL", "10", "100000"), 3
        )
        assert observation.fills == (
            SimulatedFill("10", "0.00001"),
            SimulatedFill("10", "99999.99999"),
        )
        assert not any(context.flags.values())


@pytest.mark.parametrize(
    "seed,count,digest",
    [
        (0, 200, "bb22afb0145ddac649abb3d7b88196aea62f063418b1750880169ed3fa6cae84"),
        (2**64 - 1, 200, "4006564d25577ee9c49a31b9ea95efca56d1d075f43a1f124f7c4daf89b32da9"),
        (20260831, 1000, "34e1acabefed30d850a1fe1bad0d22ab7b11bd16189d62799e6b41637220940e"),
    ],
)
def test_incremental_generation_matches_v1_reference_snapshot_stream(seed, count, digest):
    assert trace_sha256(generate_book_replay_trace(seed, count)) == digest


def test_generated_sampling_population_matches_reference_after_each_event():
    from tracebook.book_replay import BookReplayConfig
    from tracebook.book_replay.campaign import _track_order

    reference = ReferenceBookReplayAdapter(BookReplayConfig())
    active = []
    for index, event in enumerate(generate_book_replay_trace(0, 150), 1):
        reference.apply(event, index)
        _track_order(active, event)
        expected = sorted(
            (book.symbol, order.order_id, side, order.price, order.quantity)
            for book in reference.snapshot().books
            for side, orders in (("BUY", book.bids), ("SELL", book.asks))
            for order in orders
        )
        assert [(o.symbol, o.order_id, o.side, o.price, o.quantity) for o in active] == expected


def test_coverage_counts_only_concurrent_orders_after_update_or_delete():
    add = BookReplayEvent("add", "TEST", 1, "BUY", "100", "1")
    other = BookReplayEvent("add", "TEST", 2, "SELL", "99", "1")
    join = BookReplayEvent("update", "TEST", 2, "BUY", "100", "1")
    move = BookReplayEvent("update", "TEST", 2, "BUY", "99", "1")
    delete = BookReplayEvent("delete", "TEST", 1)

    def covered(*events):
        return measure_book_replay_coverage([events]).covered

    assert "same-level-fifo" in covered(add, other, join)
    assert "multi-level-depth" in covered(add, other, move)
    assert "multi-level-depth" not in covered(other, join, move)
    assert "same-level-fifo" not in covered(add, other, delete, join)
    assert "multi-level-depth" not in covered(add, other, delete, move)


def test_multiple_symbols_requires_a_shared_replay_session():
    left = BookReplayEvent("add", "LEFT", 1, "BUY", "100", "1")
    right = BookReplayEvent("add", "RIGHT", 1, "BUY", "100", "1")
    assert "multiple-symbols" not in measure_book_replay_coverage([[left], [right]]).covered
    assert measure_book_replay_coverage([[left, right]]).covered == ("l3-add", "multiple-symbols")


def test_minimization_preserves_protocol_error_values_for_the_same_event():
    from dataclasses import replace

    first = BookReplayEvent("add", "TEST", 1, "BUY", "99", "1")
    second = BookReplayEvent("add", "TEST", 2, "BUY", "99", "1")

    class BadCount(ReferenceBookReplayAdapter):
        def apply(self, event, index):
            observation = super().apply(event, index)
            return replace(observation, order_count=0) if event == second else observation

    result = minimize_book_replay_failure([first, second], BadCount)
    assert result.events == (first, second)
    assert result.report.divergence.kind == "invalid_order_count"
    assert result.report.divergence.reference == 2


def test_campaign_rejects_protocol_failure_with_different_snapshot_evidence():
    from dataclasses import replace

    instances = []

    class BadCount(ReferenceBookReplayAdapter):
        def __init__(self, config):
            super().__init__(config)
            instances.append(self)

        def apply(self, event, index):
            return replace(super().apply(event, index), order_count=len(instances) + 1)

    with pytest.raises(BookReplayError, match="changed the original divergence on replay"):
        run_book_replay_campaign(BadCount, traces=1, events_per_trace=5)
    assert len(instances) == 2


def test_minimizer_can_still_reduce_unconditional_shutdown_failure_to_empty_trace():
    class BadClose(ReferenceBookReplayAdapter):
        def close(self):
            raise RuntimeError("shutdown failed")

    result = minimize_book_replay_failure(generate_book_replay_trace(5, 4), BadClose)
    assert result.events == ()
    assert result.to_dict()["retained_event_indexes"] == []
    assert result.report.divergence.kind == "adapter_close_error"
    assert result.one_minimal


@pytest.mark.parametrize("max_runs,kept", [(1, [1, 2, 3, 4, 5]), (100, [3, 4, 5])])
def test_reduced_trace_tracks_original_positions_even_for_repeated_events(max_runs, kept):
    first, second, update = generate_book_replay_trace(123, 3)
    source = (first, BookReplayEvent("delete", "TEST", 1), first, second, update, second)
    result = minimize_book_replay_failure(
        iter(source), _ReorderingAdapter, trace_name="captured.jsonl", max_runs=max_runs
    )
    payload = result.to_dict()
    assert payload["original_report"]["trace"] == {
        "name": "captured.jsonl",
        "sha256": trace_sha256(source),
        "event_count": 6,
    }
    assert payload["original_report"]["divergence"]["event_index"] == 5
    assert payload["retained_event_indexes"] == kept
    assert tuple(source[i - 1] for i in kept) == result.events
    assert payload["book_replay_report"]["trace"]["sha256"] == trace_sha256(result.events)


def test_cli_minimize_stdout_is_exactly_one_json_document(tmp_path, monkeypatch, capsys):
    from tracebook.book_replay import cli

    monkeypatch.setattr(cli, "_candidate_factory", lambda args: _ReorderingAdapter)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "".join(json.dumps(e.to_dict()) + "\n" for e in generate_book_replay_trace(0, 3))
    )
    reduced = tmp_path / "reduced.jsonl"
    assert (
        main(["minimize", str(trace), "--events-output", str(reduced), "--candidate", "fixture"])
        == 1
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["minimized_event_count"] == 3
    assert str(reduced) in captured.err


@pytest.mark.parametrize("command", ["run", "campaign", "minimize"])
def test_cli_file_reports_surface_the_original_divergence(command, tmp_path, monkeypatch, capsys):
    from tracebook.book_replay import cli

    monkeypatch.setattr(cli, "_candidate_factory", lambda args: _ReorderingAdapter)
    report = tmp_path / "report.json"
    args = [command]
    if command != "campaign":
        trace = tmp_path / "trace.jsonl"
        events = (BookReplayEvent("delete", "OTHER", 9), *generate_book_replay_trace(0, 3))
        trace.write_text("".join(json.dumps(e.to_dict()) + "\n" for e in events))
        args.append(str(trace))
    if command == "minimize":
        args.extend(["--events-output", str(tmp_path / "reduced.jsonl")])
    assert main([*args, "--output", str(report), "--candidate", "fixture"]) == 1
    messages = capsys.readouterr().err
    location = "trace 1, event 3" if command == "campaign" else "event 4"
    assert f"{location} at $.state.books[0].bids[0].order_id" in messages
    assert "Reference 1, candidate 2" in messages
    if command != "run":
        assert "Reduced to 3 events (one-minimal)" in messages


@pytest.mark.parametrize("mutation", ["metadata", "run_count", "unpaired", "full_hash"])
def test_saved_campaign_control_cannot_disagree_with_reduced_evidence(mutation):
    from tracebook.book_replay import read_book_replay_evidence

    payload = run_book_replay_campaign(
        _ReorderingAdapter,
        traces=1,
        events_per_trace=18,
        control_factory=ReferenceBookReplayAdapter,
    ).to_dict()
    control = payload["traces"][0]["control_report"]
    if mutation == "metadata":
        control["candidate_engine"]["revision"] = "swapped"
    elif mutation == "run_count":
        payload["control_runs"] += 1
    elif mutation == "full_hash":
        control["trace"]["sha256"] = "0" * 64
    else:
        for key in ("control_report", "original_control_report", "control_runs"):
            del payload["failure"]["minimization"][key]
    with pytest.raises(BookReplayError):
        read_book_replay_evidence(payload)
