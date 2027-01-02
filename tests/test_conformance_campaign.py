import json
import shlex
import shutil
import sys
import threading
from decimal import Context, Decimal, Inexact, localcontext
from xml.etree import ElementTree
from pathlib import Path

import pytest
import tracebook.conformance.campaign as campaign_module

from tracebook.conformance import (
    CAMPAIGN_GENERATOR_VERSION,
    BookSnapshot,
    BookState,
    CampaignProfile,
    ConformanceConfig,
    ConformanceError,
    EngineMetadata,
    Observation,
    ReferenceEngineAdapter,
    campaign_profile_names,
    generate_campaign_trace,
    get_campaign_profile,
    is_partial_fill_priority_probe,
    is_queue_priority_probe,
    run_campaign,
    run_reproduction,
    write_campaign_artifacts,
)
from tracebook.conformance.cli import main
from tracebook.conformance.model import trace_sha256
from tracebook.conformance.semantic_coverage import measure_semantic_coverage
from tracebook.core.order import OrderType
from tracebook.events import load_market_events

ROOT = Path(__file__).parents[1]
EXAMPLE_ADAPTER = ROOT / "examples" / "conformance_adapter.py"
FAULTY_ADAPTER = ROOT / "tests" / "fixtures" / "faulty_campaign_adapter.py"


class _DroppingFirstAdapter:
    def __init__(self, config):
        self._inner = ReferenceEngineAdapter(config)
        self.metadata = EngineMetadata("dropping-first", "1", "Python")
        self._target = None

    def apply(self, event, index):
        observation = self._inner.apply(event, index)
        if self._target is None and event.op == "new":
            for book in self._inner.snapshot().books:
                if any(order.order_id == event.order_id for order in book.bids + book.asks):
                    self._target = (event.symbol, event.order_id)
                    break
        state = self.snapshot()
        return Observation(
            index,
            observation.outcome,
            observation.trades,
            state.digest(),
            state.order_count,
        )

    def snapshot(self):
        state = self._inner.snapshot()
        if self._target is None:
            return state
        target_symbol, target_order_id = self._target
        return BookState(
            tuple(
                BookSnapshot(
                    book.symbol,
                    tuple(
                        order
                        for order in book.bids
                        if (book.symbol, order.order_id) != (target_symbol, target_order_id)
                    ),
                    tuple(
                        order
                        for order in book.asks
                        if (book.symbol, order.order_id) != (target_symbol, target_order_id)
                    ),
                )
                for book in state.books
            )
        )

    def close(self):
        self._inner.close()


def test_campaign_generator_is_versioned_deterministic_and_stateful():
    first = generate_campaign_trace("fifo-limit-v1", seed=42, event_count=80)
    second = generate_campaign_trace("fifo-limit-v1", seed=42, event_count=80)

    assert CAMPAIGN_GENERATOR_VERSION == 2
    assert campaign_profile_names() == (
        "fifo-decimal-v1",
        "fifo-full-v1",
        "fifo-limit-v1",
        "fifo-partial-fill-v1",
    )
    assert first == second
    assert trace_sha256(first) == (
        "sha256:1ded355da7f1e8b553868d8e52077b2decd9f3fd2107a963dbd5728a82035f22"
    )
    assert {event.symbol for event in first} == {
        "ALPHA",
        "BETA",
        "FIFO-PRIORITY-PROBE",
    }
    assert {event.op for event in first} >= {"new", "cancel", "reduce", "replace", "clear"}
    assert all(event.op != "update" for event in first)
    assert {event.order_type for event in first if event.op == "new"} == {OrderType.LIMIT}


def test_decimal_profile_has_the_limit_contract_with_realistic_quantities():
    profile = get_campaign_profile("fifo-decimal-v1")
    declared, limit = profile.to_dict(), get_campaign_profile("fifo-limit-v1").to_dict()
    assert declared.keys() == limit.keys()
    assert {key for key in limit if declared[key] != limit[key]} == {"name", "description"}

    traces = [generate_campaign_trace(profile, seed, 200) for seed in range(5)]
    events = [event for trace in traces for event in trace if "PROBE" not in event.symbol]
    quantities = [Decimal(repr(event.quantity)) for event in events if event.quantity is not None]
    assert all(Decimal("0.01") <= quantity <= 20_000 for quantity in quantities)
    assert all(quantity == round(quantity, 2) for quantity in quantities)
    assert sum(quantity > 1_000 and quantity % 1 != 0 for quantity in quantities) > 400
    prices = {event.price for event in events if event.price is not None}
    assert prices == {99.98, 99.99, 100.0, 100.01, 100.02}
    coverage = measure_semantic_coverage(traces, profile.config, profile.capabilities)
    assert coverage.to_dict()["coverage_ratio"] == 1.0
    assert trace_sha256(generate_campaign_trace(profile, 42, 80)) == (
        "sha256:340c3dbb1d11408e111f3c2b39875443ad8075bd27f7d977e6bdb37a094a2423"
    )


def test_decimal_profile_reductions_are_half_or_everything_in_whole_cents():
    adapter = ReferenceEngineAdapter(ConformanceConfig())
    reductions = 0
    for index, event in enumerate(generate_campaign_trace("fifo-decimal-v1", 3, 2_000), 1):
        if event.op == "reduce" and "PROBE" not in event.symbol:
            remaining = next(
                Decimal(order.remaining_quantity)
                for book in adapter.snapshot().books
                if book.symbol == event.symbol
                for order in book.bids + book.asks
                if order.order_id == event.order_id
            )
            half = remaining // Decimal("0.02") * Decimal("0.01")
            assert Decimal(repr(event.quantity)) == (half or remaining)
            reductions += 1
        adapter.apply(event, index)
    assert reductions > 100


@pytest.mark.parametrize("remaining,reduction", [("0.01", "0.01"), ("0.03", "0.01"), ("5", "2.5")])
def test_decimal_profile_never_reduces_by_zero(remaining, reduction):
    profile = get_campaign_profile("fifo-decimal-v1")
    assert campaign_module._reduction(Decimal(remaining), profile) == Decimal(reduction)


@pytest.mark.parametrize("profile", campaign_profile_names())
@pytest.mark.parametrize("traps", [[], [Inexact]])
def test_generator_isolates_the_callers_decimal_context(profile, traps):
    expected = generate_campaign_trace(profile, 42, 200)
    with localcontext(Context(prec=3, traps=traps)) as caller:
        actual = generate_campaign_trace(profile, 42, 200)
        assert caller.prec == 3
        assert not caller.flags[Inexact]
    assert actual == expected
    assert trace_sha256(actual) == trace_sha256(expected)


def test_full_fifo_profile_generates_every_instruction_type():
    events = generate_campaign_trace("fifo-full-v1", seed=7, event_count=200)

    generated_types = {event.order_type for event in events if event.op == "new"}
    assert generated_types == {
        OrderType.LIMIT,
        OrderType.MARKET,
        OrderType.IOC,
        OrderType.FOK,
    }


def test_seed_42_campaign_pins_event_173_probe_and_semantic_coverage():
    result = run_campaign(
        ReferenceEngineAdapter,
        profile="fifo-limit-v1",
        seed=42,
        traces=1,
        events_per_trace=200,
    )
    events = result.traces[0].events

    assert is_queue_priority_probe(events, 173)
    assert result.campaign_id == (
        "sha256:381610e86959a389ff52786c9722f4ee50ef92a97ca2f99af54ceedd8dd63bd6"
    )
    assert result.semantic_coverage.covered_capabilities == (
        "limit-orders",
        "fifo-price-time-priority",
        "partial-fills",
        "cancellation",
        "reduction",
        "replacement",
        "book-clear",
        "duplicate-active-order-id",
        "inactive-lifecycle-request",
        "multiple-symbols",
    )
    assert result.semantic_coverage.queue_priority_probes == 1
    assert result.to_dict()["semantic_coverage"]["coverage_ratio"] == 1.0


def test_partial_fill_profile_pins_the_four_event_continuation_probe():
    result = run_campaign(
        ReferenceEngineAdapter,
        profile="fifo-partial-fill-v1",
        seed=42,
        traces=1,
        events_per_trace=200,
    )
    events = result.traces[0].events

    assert is_partial_fill_priority_probe(events, 173)
    assert not is_queue_priority_probe(events, 173)
    assert result.conformant is True
    assert result.campaign_id == (
        "sha256:e5c7a95c554db8f46097f0e613edf0bc47a7c1df343c1e3ef22e002bb5efdec2"
    )
    assert result.semantic_coverage.queue_priority_probes == 1
    assert result.to_dict()["semantic_coverage"]["coverage_ratio"] == 1.0

    minimal_events = generate_campaign_trace("fifo-partial-fill-v1", seed=42, event_count=4)
    assert is_partial_fill_priority_probe(minimal_events)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"seed": -1}, "seed"),
        ({"event_count": 0}, "event_count"),
        ({"profile": "missing"}, "unknown campaign profile"),
    ],
)
def test_campaign_generator_rejects_invalid_configuration(kwargs, message):
    values = {"profile": "fifo-limit-v1", "seed": 1, "event_count": 10}
    values.update(kwargs)

    with pytest.raises(ConformanceError, match=message):
        generate_campaign_trace(**values)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"order_types": ()}, "start with LIMIT"),
        ({"order_types": (OrderType.IOC,)}, "start with LIMIT"),
        ({"symbols": ()}, "non-empty tuple"),
        ({"symbols": ("ALPHA", "ALPHA")}, "unique non-empty strings"),
    ],
)
def test_campaign_profile_rejects_unsafe_custom_shapes(kwargs, message):
    values = {
        "name": "custom-v1",
        "description": "A custom profile.",
        "config": ConformanceConfig(),
        "order_types": (OrderType.LIMIT,),
        "symbols": ("ALPHA",),
    }
    values.update(kwargs)

    with pytest.raises(ConformanceError, match=message):
        CampaignProfile(**values)


def test_conformant_campaign_has_stable_identity_and_atomic_artifact(tmp_path):
    result = run_campaign(
        ReferenceEngineAdapter,
        profile="fifo-limit-v1",
        seed=123,
        traces=3,
        events_per_trace=25,
        max_minimize_runs=10,
    )
    destination = tmp_path / "campaign"
    report_path = write_campaign_artifacts(result, destination)
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert result.conformant is True
    assert len(result.traces) == 3
    assert payload["artifact_type"] == "tracebook.conformance.campaign"
    assert payload["campaign_id"] == result.campaign_id
    assert payload["completed_traces"] == 3
    assert payload["generated_events"] == 75
    assert payload["candidate_runs"] == 3
    assert payload["failure"] is None
    assert [trace["seed"] for trace in payload["traces"]] == [trace.seed for trace in result.traces]
    assert not (destination / ".tracebook-campaign-reservation").exists()

    with pytest.raises(ConformanceError, match="already exists"):
        write_campaign_artifacts(result, destination)
    assert not (destination / ".tracebook-campaign-reservation").exists()


def test_campaign_artifact_writer_rejects_an_active_output_reservation(tmp_path):
    result = run_campaign(
        ReferenceEngineAdapter,
        traces=1,
        events_per_trace=1,
        max_minimize_runs=1,
    )
    destination = tmp_path / "campaign"
    marker = destination / ".tracebook-campaign-reservation"

    with campaign_module._CampaignOutputReservation(destination):
        assert marker.is_file()
        with pytest.raises(ConformanceError, match="already exists"):
            write_campaign_artifacts(result, destination)

    assert marker.is_file()


def test_campaign_artifact_writer_validates_before_reserving_output(tmp_path):
    destination = tmp_path / "campaign"

    with pytest.raises(ConformanceError, match="result must be"):
        write_campaign_artifacts(None, destination)

    assert not destination.exists()


def test_campaign_artifact_writer_fails_closed_without_directory_fds(tmp_path, monkeypatch):
    result = run_campaign(
        ReferenceEngineAdapter,
        traces=1,
        events_per_trace=1,
        max_minimize_runs=1,
    )
    destination = tmp_path / "new-parent" / "campaign"
    monkeypatch.setattr(campaign_module, "_DIRECTORY_FD_SUPPORTED", False)

    with pytest.raises(ConformanceError, match="descriptor-relative"):
        write_campaign_artifacts(result, destination)

    assert not destination.parent.exists()


def test_campaign_artifact_writer_serializes_concurrent_writers(tmp_path, monkeypatch):
    result = run_campaign(
        ReferenceEngineAdapter,
        traces=1,
        events_per_trace=1,
        max_minimize_runs=1,
    )
    destination = tmp_path / "campaign"
    entered_write = threading.Event()
    release_write = threading.Event()
    writer_errors = []
    original_write_json = campaign_module._write_json

    def blocking_write(path, payload):
        if path.name == "campaign.json":
            entered_write.set()
            release_write.wait(timeout=5)
        original_write_json(path, payload)

    def first_writer():
        try:
            write_campaign_artifacts(result, destination)
        except Exception as exc:  # pragma: no cover - asserted in the parent thread
            writer_errors.append(exc)

    monkeypatch.setattr(campaign_module, "_write_json", blocking_write)
    writer = threading.Thread(target=first_writer)
    writer.start()
    try:
        assert entered_write.wait(timeout=5)
        with pytest.raises(ConformanceError, match="already exists"):
            write_campaign_artifacts(result, destination)
    finally:
        release_write.set()
        writer.join(timeout=5)

    assert not writer.is_alive()
    assert writer_errors == []
    assert (destination / "campaign.json").is_file()
    assert not (destination / ".tracebook-campaign-reservation").exists()


def test_campaign_writer_never_replaces_a_changed_reservation(tmp_path):
    result = run_campaign(
        ReferenceEngineAdapter,
        traces=1,
        events_per_trace=1,
        max_minimize_runs=1,
    )
    destination = tmp_path / "campaign"

    with campaign_module._CampaignOutputReservation(destination) as reservation:
        shutil.rmtree(destination)
        destination.mkdir()
        with pytest.raises(ConformanceError, match="reservation changed"):
            reservation.write(result)

    assert destination.is_dir()
    assert tuple(destination.iterdir()) == ()


def test_campaign_commit_stays_bound_to_reserved_inode_during_symlink_swap(tmp_path, monkeypatch):
    if not campaign_module._DIRECTORY_FD_SUPPORTED:
        pytest.skip("descriptor-relative directory operations are unavailable")

    result = run_campaign(
        ReferenceEngineAdapter,
        traces=1,
        events_per_trace=1,
        max_minimize_runs=1,
    )
    destination = tmp_path / "campaign"
    displaced = tmp_path / "displaced-reservation"
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    sentinel = unrelated / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    original_unlink = campaign_module._unlink_relative

    def swap_then_unlink(name, directory_fd):
        destination.rename(displaced)
        destination.symlink_to(unrelated, target_is_directory=True)
        original_unlink(name, directory_fd)

    monkeypatch.setattr(campaign_module, "_unlink_relative", swap_then_unlink)

    with campaign_module._CampaignOutputReservation(destination) as reservation:
        with pytest.raises(ConformanceError, match="changed during commit"):
            reservation.write(result)

    assert destination.is_symlink()
    assert tuple(path.name for path in unrelated.iterdir()) == ("keep.txt",)
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert (displaced / "campaign.json").is_file()
    assert (displaced / ".tracebook-campaign-reservation").is_file()


def test_campaign_automatically_minimizes_and_persists_first_failure(tmp_path):
    result = run_campaign(
        _DroppingFirstAdapter,
        seed=9,
        traces=5,
        events_per_trace=40,
        max_minimize_runs=20,
    )
    destination = tmp_path / "failed-campaign"
    report_path = write_campaign_artifacts(result, destination)
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert result.conformant is False
    assert len(result.traces) == 1
    assert result.failure is not None
    assert len(result.failure.minimization.events) == 1
    assert result.failure.minimization.one_minimal is True
    assert payload["failure"]["target_category"] == "book_state"
    assert payload["failure"]["minimized_event_count"] == 1
    assert len(load_market_events(destination / "failure" / "original.jsonl")) == 1
    assert len(load_market_events(destination / "failure" / "minimized.jsonl")) == 1
    assert len(load_market_events(destination / "original.jsonl")) == 1
    assert len(load_market_events(destination / "reduced.jsonl")) == 1
    assert (destination / "failure.json").is_file()
    assert (destination / "failure" / "original-report.json").is_file()
    assert (destination / "failure" / "minimization.json").is_file()


def test_campaign_rejects_engine_identity_changes_before_minimized_artifacts():
    class ChangesAfterCampaignTrace:
        def __init__(self):
            self.calls = 0

        def __call__(self, config):
            self.calls += 1
            adapter = _DroppingFirstAdapter(config)
            version = "campaign" if self.calls == 1 else "minimization"
            adapter.metadata = EngineMetadata("changing-adapter", version, "Python")
            return adapter

    with pytest.raises(ConformanceError, match="metadata changed during minimization"):
        run_campaign(
            ChangesAfterCampaignTrace(),
            traces=1,
            events_per_trace=10,
            max_minimize_runs=10,
        )


def test_campaign_cli_returns_one_and_writes_reproducer_for_divergence(tmp_path, capsys):
    output = tmp_path / "cli-campaign"

    exit_code = main(
        [
            "campaign",
            "--output-dir",
            str(output),
            "--seed",
            "9",
            "--traces",
            "2",
            "--events-per-trace",
            "20",
            "--max-minimize-runs",
            "20",
            "--candidate",
            sys.executable,
            str(FAULTY_ADAPTER),
        ]
    )

    assert exit_code == 1
    output_text = capsys.readouterr().out
    assert "Divergence detected at original event 1" in output_text
    assert "Reduced reproducer: 1 events" in output_text
    assert (output / "campaign.json").is_file()
    assert len(load_market_events(output / "failure" / "minimized.jsonl")) == 1


def test_campaign_cli_runs_external_conformant_adapter(tmp_path):
    output = tmp_path / "external-campaign"

    exit_code = main(
        [
            "campaign",
            "--output-dir",
            str(output),
            "--seed",
            "11",
            "--traces",
            "2",
            "--events-per-trace",
            "10",
            "--candidate",
            sys.executable,
            str(EXAMPLE_ADAPTER),
        ]
    )

    assert exit_code == 0
    assert json.loads((output / "campaign.json").read_text())["conformant"] is True


def test_corpus_candidate_cmd_json_junit_and_reproduction_paths(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    campaign_junit = tmp_path / "campaign.xml"
    candidate_cmd = shlex.join([sys.executable, str(FAULTY_ADAPTER)])

    campaign_exit = main(
        [
            "campaign",
            "--profile",
            "fifo-limit-v1",
            "--seed",
            "9",
            "--traces",
            "1000",
            "--events-per-trace",
            "20",
            "--candidate-cmd",
            candidate_cmd,
            "--corpus-dir",
            str(corpus),
            "--stop-after-first",
            "--junit-output",
            str(campaign_junit),
        ]
    )

    assert campaign_exit == 1
    failure_dir = next(corpus.iterdir())
    metadata = json.loads((failure_dir / "failure.json").read_text(encoding="utf-8"))
    campaign_xml = ElementTree.parse(campaign_junit).getroot()
    assert metadata["artifact_type"] == "tracebook.conformance.failure"
    assert metadata["original_event_count"] == 1
    assert metadata["reduced_event_count"] == 1
    assert campaign_xml.attrib["tests"] == "1"
    assert campaign_xml.attrib["failures"] == "1"

    reproduction_json = tmp_path / "reproduction.json"
    reproduction_junit = tmp_path / "reproduction.xml"
    reproduce_exit = main(
        [
            "reproduce",
            str(failure_dir / "reduced.jsonl"),
            "--candidate-cmd",
            candidate_cmd,
            "--output",
            str(reproduction_json),
            "--junit-output",
            str(reproduction_junit),
        ]
    )

    output = capsys.readouterr().out
    reproduction = json.loads(reproduction_json.read_text(encoding="utf-8"))
    reproduction_xml = ElementTree.parse(reproduction_junit).getroot()
    assert reproduce_exit == 0
    assert reproduction["artifact_type"] == "tracebook.conformance.reproduction"
    assert reproduction["reproduced"] is True
    assert reproduction_xml.attrib["failures"] == "0"
    assert "Reproduction: exact match" in output

    corrupted_metadata = {**metadata, "reduced_trace_sha256": "sha256:" + "0" * 64}
    with pytest.raises(ConformanceError, match="trace hash"):
        run_reproduction(
            load_market_events(failure_dir / "reduced.jsonl"),
            ReferenceEngineAdapter,
            ConformanceConfig(),
            expected=corrupted_metadata,
        )


def test_campaign_cli_rejects_existing_output_before_running(tmp_path, monkeypatch, capsys):
    output = tmp_path / "existing"
    output.mkdir()

    def unexpected_run(*args, **kwargs):
        pytest.fail("campaign ran before output preflight")

    monkeypatch.setattr("tracebook.conformance.cli.run_campaign", unexpected_run)

    exit_code = main(
        [
            "campaign",
            "--output-dir",
            str(output),
            "--candidate",
            "unused-adapter",
        ]
    )

    assert exit_code == 2
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize("artifact_option", ["--output-dir", "--corpus-dir"])
def test_campaign_cli_rejects_junit_inside_artifact_tree_before_running(
    tmp_path, monkeypatch, capsys, artifact_option
):
    destination = tmp_path / "campaign-artifacts"

    def unexpected_run(*args, **kwargs):
        pytest.fail("campaign ran before JUnit path preflight")

    monkeypatch.setattr("tracebook.conformance.cli.run_campaign", unexpected_run)
    exit_code = main(
        [
            "campaign",
            artifact_option,
            str(destination),
            "--junit-output",
            str(destination / "campaign.json"),
            "--candidate",
            "unused-adapter",
        ]
    )

    assert exit_code == 2
    assert "outside artifact directories" in capsys.readouterr().err
    assert not destination.exists()


def test_campaign_cli_reserves_output_before_candidate_work(tmp_path, monkeypatch):
    result = run_campaign(
        ReferenceEngineAdapter,
        traces=1,
        events_per_trace=1,
        max_minimize_runs=1,
    )
    output = tmp_path / "campaign"
    run_started = threading.Event()
    release_run = threading.Event()
    run_calls = []
    first_exit_codes = []

    def blocking_run(*args, **kwargs):
        run_calls.append(True)
        run_started.set()
        release_run.wait(timeout=5)
        return result

    def first_cli():
        first_exit_codes.append(
            main(
                [
                    "campaign",
                    "--output-dir",
                    str(output),
                    "--candidate",
                    "unused-adapter",
                ]
            )
        )

    monkeypatch.setattr("tracebook.conformance.cli.run_campaign", blocking_run)
    first = threading.Thread(target=first_cli)
    first.start()
    try:
        assert run_started.wait(timeout=5)
        assert (output / ".tracebook-campaign-reservation").is_file()
        second_exit_code = main(
            [
                "campaign",
                "--output-dir",
                str(output),
                "--candidate",
                "unused-adapter",
            ]
        )
    finally:
        release_run.set()
        first.join(timeout=5)

    assert not first.is_alive()
    assert first_exit_codes == [0]
    assert second_exit_code == 2
    assert run_calls == [True]
    assert (output / "campaign.json").is_file()
    assert not (output / ".tracebook-campaign-reservation").exists()


def test_campaign_is_wired_into_docs_and_ci():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    conformance_docs = (ROOT / "docs" / "conformance.md").read_text(encoding="utf-8")
    ci_workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    external_workflow = (ROOT / ".github" / "workflows" / "python-matching-engine.yml").read_text(
        encoding="utf-8"
    )

    assert "four-event JSONL reproducer" in readme
    assert "tracebook qualify --profile fifo-limit-v1" in readme
    assert "tracebook-conformance reproduce" in conformance_docs
    assert "Generator version 2 specifies SplitMix64" in conformance_docs
    assert "fifo-partial-fill-v1" in conformance_docs
    assert "run: just wheel-smoke" in ci_workflow
    assert "bash tools/smoke_wheel_pair.sh" in (ROOT / "justfile").read_text()
    assert "tracebook-conformance campaign" in (ROOT / "tools/smoke_wheel_pair.sh").read_text()
    assert "--profile fifo-limit-v1" in external_workflow
    assert "--events-per-trace 50" in external_workflow


@pytest.mark.parametrize("flag", ["--output", "--junit-output"])
def test_reproduction_outputs_cannot_replace_discovered_metadata(tmp_path, flag):
    result = run_campaign(_DroppingFirstAdapter, traces=1, events_per_trace=5)
    report_path = write_campaign_artifacts(result, tmp_path / "case")
    trace = report_path.parent / "reduced.jsonl"
    metadata = report_path.parent / "failure.json"
    original = metadata.read_bytes()
    assert (
        main(
            [
                "reproduce",
                str(trace),
                flag,
                str(metadata),
                "--candidate",
                sys.executable,
                str(EXAMPLE_ADAPTER),
            ]
        )
        == 2
    )
    assert metadata.read_bytes() == original


@pytest.mark.parametrize("changed", ["campaign", "marker", "extra"])
def test_campaign_publication_checks_installed_files_before_removing_marker(
    tmp_path, monkeypatch, changed
):
    result = run_campaign(ReferenceEngineAdapter, traces=1, events_per_trace=1)
    destination = tmp_path / "campaign"
    marker = destination / ".tracebook-campaign-reservation"
    write = campaign_module._write_exclusive_bytes

    def change_after_write(name, payload, directory_fd):
        installed = write(name, payload, directory_fd)
        if name == "summary.json":
            if changed == "campaign":
                report = destination / "campaign.json"
                data = report.read_bytes()
                report.write_bytes(data.replace(b'"seed": 1337', b'"seed": 9999'))
            elif changed == "marker":
                marker.write_bytes(b"foreign")
            else:
                summary = destination / name
                summary.rename(tmp_path / "old")
                summary.write_bytes(payload)
        return installed

    monkeypatch.setattr(campaign_module, "_write_exclusive_bytes", change_after_write)
    with campaign_module._CampaignOutputReservation(destination) as reservation:
        with pytest.raises(ConformanceError, match="changed before commit"):
            reservation.write(result, extra_files={"summary.json": b"{}"})
    assert marker.is_file()
    if changed == "marker":
        assert marker.read_bytes() == b"foreign"


@pytest.mark.parametrize("changed", ["failure-directory", "nested-report", "top-level"])
def test_campaign_reinstates_marker_if_failure_bundle_changes_at_commit(
    tmp_path, monkeypatch, changed
):
    result = run_campaign(_DroppingFirstAdapter, seed=9, traces=1, events_per_trace=10)
    destination = tmp_path / "campaign"
    unlink = campaign_module._unlink_relative

    def change_at_unlink(name, directory_fd):
        unlink(name, directory_fd)
        if changed == "failure-directory":
            (destination / "failure").rename(tmp_path / "displaced")
            (destination / "failure").mkdir()
        elif changed == "nested-report":
            (destination / "failure/minimization.json").write_bytes(b"{}")
        else:
            (destination / "reduced.jsonl").write_bytes(b"{}")

    monkeypatch.setattr(campaign_module, "_unlink_relative", change_at_unlink)
    with pytest.raises(ConformanceError, match="changed during commit"):
        write_campaign_artifacts(result, destination)
    assert (destination / ".tracebook-campaign-reservation").is_file()
