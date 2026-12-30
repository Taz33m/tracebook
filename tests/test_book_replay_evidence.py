import json

import pytest

from tests.test_book_replay_revisions import (
    Reference,
    Faulty,
    Unavailable,
    OtherFailure,
    CONTROL,
    CANDIDATE,
)
from tracebook.book_replay import (
    BookReplayError,
    compare_book_replay_revisions,
    generate_book_replay_trace,
    run_book_replay,
    read_book_replay_evidence,
    recheck_book_replay,
    run_book_replay_campaign,
    minimize_book_replay_failure,
)
from tracebook.book_replay.cli import main


@pytest.mark.parametrize(
    "factory,verdict,code",
    [
        (Reference, "resolved", 0),
        (Faulty, "reproduced", 1),
        (OtherFailure, "changed_failure", 1),
        (Unavailable, "operational_failure", 2),
    ],
)
def test_recheck_distinguishes_new_failure_from_resolution(factory, verdict, code):
    trace = generate_book_replay_trace(0, 18)
    payload = run_book_replay(trace, Faulty, verify_snapshots=True).to_dict()
    result = recheck_book_replay(read_book_replay_evidence(payload, trace), factory)
    assert (result["verdict"], result["exit_code"]) == (verdict, code)
    assert result["current_report"]["verify_snapshots"]


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("trace", "event_count", True),
        ("trace", "sha256", "abcd"),
        ("divergence", "reference", 55),
        ("divergence", "event_index", False),
        ("divergence", "event", {}),
        ("divergence", "path", "$.oops"),
        ("divergence", "close_error", "shutdown failed"),
        ("divergence", "candidate", True),
    ],
)
def test_recheck_rejects_invalid_input_evidence(section, key, value):
    trace = generate_book_replay_trace(4, 3)
    payload = run_book_replay(trace, Faulty).to_dict()
    payload[section][key] = value
    with pytest.raises(BookReplayError):
        read_book_replay_evidence(payload, trace)


def test_recheck_cli_requires_explicit_source_and_allows_new_revision(tmp_path, capsys):
    trace, report = tmp_path / "trace", tmp_path / "report"
    assert main(["generate", "--trace-seed", "7", "--events", "18", "--output", str(trace)]) == 0
    assert main(["run", str(trace), "--output", str(report), "--candidate-cmd", CANDIDATE]) == 1
    args = ["recheck", str(report), "--candidate-cmd", CONTROL]
    assert main(args) == 2
    capsys.readouterr()
    assert main([*args, "--events", str(trace)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "resolved"


def _saved_reduction():
    add, second, update = generate_book_replay_trace(0, 3)
    trace = (add, add, second, update, second)
    payload = minimize_book_replay_failure(trace, Faulty, control_factory=Reference).to_dict()
    return trace, payload


def test_reconstruct_reduction_from_explicit_events_with_duplicate_adds():
    trace, payload = _saved_reduction()
    saved = read_book_replay_evidence(payload, iter(trace))
    assert saved.control.conformant and saved.control.trace_hash == saved.report.trace_hash
    assert saved.events == (trace[0], trace[2], trace[3])
    assert saved.source_indexes[-1] == 4
    assert recheck_book_replay(saved, Faulty)["verdict"] == "reproduced"


@pytest.mark.parametrize(
    "field,value",
    [
        ("retained_event_indexes", [2, 2, 4]),
        ("retained_event_indexes", [True, 3, 4]),
        ("retained_event_indexes", [1, 3, 5]),
        ("retained_event_indexes", [1, 4, 3]),
        ("original_event_count", 3),
        ("minimized_trace_sha256", "bad"),
        ("reduction_percent", 0.0),
        ("target_category", "outcome"),
        ("control_report", None),
        ("runs", False),
    ],
)
def test_reduction_rejects_inconsistent_provenance(field, value):
    trace, payload = _saved_reduction()
    payload[field] = value
    with pytest.raises(BookReplayError):
        read_book_replay_evidence(payload, trace)


def test_reduction_rejects_different_control_identity_and_fabricated_final_hash():
    for section in ("candidate_engine", "state"):
        trace, payload = _saved_reduction()
        report = payload["control_report"]
        if section == "state":
            report["final_state_hash"] = "0" * 64
        else:
            report["candidate_engine"]["version"] = "2"
        with pytest.raises(BookReplayError):
            read_book_replay_evidence(payload, trace)


@pytest.mark.parametrize("control", [None, Reference])
def test_failed_campaign_replays_from_embedded_evidence_without_source(tmp_path, capsys, control):
    campaign = run_book_replay_campaign(
        Faulty, traces=3, events_per_trace=50, control_factory=control
    )
    path = tmp_path / "campaign"
    path.write_text(json.dumps(campaign.to_dict()))
    assert main(["recheck", str(path), "--candidate-cmd", CANDIDATE]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "reproduced"
    assert payload["current_report"]["trace"]["event_count"] == 3


@pytest.mark.parametrize(
    "field",
    [
        "failure_id",
        "original_events",
        "minimized_events",
        "original_trace_sha256",
        "original_divergence_event",
    ],
)
def test_corrupt_campaign_identity_or_embedded_evidence_fails(field):
    payload = run_book_replay_campaign(Faulty, traces=1, events_per_trace=20).to_dict()
    payload["failure"][field] = None
    with pytest.raises(BookReplayError):
        read_book_replay_evidence(payload)


def test_paired_recheck_distinguishes_recorded_from_fresh_control_and_pins_baseline():
    trace = generate_book_replay_trace(1, 18)
    payload = compare_book_replay_revisions(trace, Reference, Faulty).to_dict()
    saved = read_book_replay_evidence(payload, trace)
    assert recheck_book_replay(saved, Faulty)["control_status"] == "recorded_only"
    checked = recheck_book_replay(saved, Faulty, control_factory=Reference)
    assert checked["control_status"] == "passed"
    assert checked["current_control_report"]["trace"]["event_count"] == 18
    assert checked["verdict"] == "reproduced"
    changed = recheck_book_replay(
        saved, Reference, control_factory=lambda c: Reference(c, engine_version="new")
    )
    assert (changed["exit_code"], changed["verdict"]) == (2, "control_identity_changed")
    payload["control_report"]["conformant"] = False
    with pytest.raises(BookReplayError):
        read_book_replay_evidence(payload, trace)


def test_strict_candidate_pin_fails_before_claiming_resolution():
    trace = generate_book_replay_trace(1, 5)
    saved = read_book_replay_evidence(run_book_replay(trace, Faulty).to_dict(), trace)
    result = recheck_book_replay(saved, Reference, require_same_engine=True)
    assert (result["exit_code"], result["verdict"]) == (2, "candidate_identity_changed")
    assert (
        recheck_book_replay(saved, Reference, control_factory=Faulty)["verdict"]
        == "control_diverged"
    )
    assert recheck_book_replay(saved, Reference, control_factory=Unavailable)["exit_code"] == 2


@pytest.mark.parametrize("side", ["control", "candidate"])
def test_repeat_catches_the_first_changed_session_and_preserves_both_reports(side):
    trace = generate_book_replay_trace(1, 5)
    saved = read_book_replay_evidence(run_book_replay(trace, Faulty).to_dict(), trace)
    attempts = iter((Reference, OtherFailure))

    def changing(config):
        return next(attempts)(config)

    result = recheck_book_replay(
        saved,
        changing if side == "candidate" else Reference,
        control_factory=changing if side == "control" else None,
        repeat=3,
    )
    assert result["verdict"] == "unstable" and result["exit_code"] == 2
    assert result["completed_runs"] == 2
    key = "current_control_report" if side == "control" else "current_report"
    assert result["first_difference"]["path"].startswith(f"$.{key}")
    assert result[key]["conformant"]
    assert not result["conflicting_run"][key]["conformant"]


def test_repeat_validates_budget_and_does_not_retry_operational_failure():
    trace = generate_book_replay_trace(1, 5)
    saved = read_book_replay_evidence(run_book_replay(trace, Faulty).to_dict(), trace)
    assert recheck_book_replay(saved, Faulty, repeat=3)["completed_runs"] == 3
    assert recheck_book_replay(saved, Unavailable, repeat=3)["completed_runs"] == 1
    with pytest.raises(BookReplayError, match="repeat"):
        recheck_book_replay(saved, lambda c: pytest.fail("unexpected session"), repeat=False)


def test_audit_checks_each_eligible_deletion_against_both_revisions():
    trace, payload = _saved_reduction()
    saved = read_book_replay_evidence(payload, trace)
    with pytest.raises(BookReplayError, match="control-cmd"):
        recheck_book_replay(saved, Faulty, audit_deletions=True)
    report = recheck_book_replay(saved, Faulty, control_factory=Reference, audit_deletions=True)
    audit = report["deletion_audit"]
    assert audit["one_minimal"] and audit["trigger_source_event"] == 4
    assert [row["removed_source_event"] for row in audit["trials"]] == list(
        saved.source_indexes[:-1]
    )
    assert all(row["control_report"]["conformant"] for row in audit["trials"])


def test_audit_disproves_minimality_when_suffix_or_setup_is_removable():
    trace, _ = _saved_reduction()
    saved = read_book_replay_evidence(run_book_replay(trace, Faulty).to_dict(), trace)
    audit = recheck_book_replay(saved, Faulty, audit_deletions=True)["deletion_audit"]
    assert not audit["one_minimal"]
    assert [t["removed_event"] for t in audit["trials"] if t["preserved"]] == [1, 2, 5]
    assert "deletion_audit" not in recheck_book_replay(saved, Reference, audit_deletions=True)


def test_audit_refuses_incomplete_or_changed_revisions():
    trace = generate_book_replay_trace(0, 3)
    saved = read_book_replay_evidence(run_book_replay(trace, Faulty).to_dict(), trace)
    for replacement, error in [(Reference, "metadata changed"), (Unavailable, "protocol failure")]:
        factories = iter((Faulty, replacement))
        with pytest.raises(BookReplayError, match=error):
            recheck_book_replay(saved, lambda c: next(factories)(c), audit_deletions=True)


@pytest.mark.parametrize("control", [Reference, None])
def test_extract_validated_campaign_as_standalone_replay_pair(tmp_path, capsys, control):
    import hashlib

    campaign = run_book_replay_campaign(
        Faulty, traces=1, events_per_trace=40, control_factory=control
    )
    artifact, events, report = [tmp_path / name for name in ("campaign", "trace", "report")]
    artifact.write_text(json.dumps(campaign.to_dict()))
    assert (
        main(["extract", str(artifact), "--output", str(report), "--events-output", str(events)])
        == 0
    )
    assert (
        hashlib.sha256(events.read_bytes()).hexdigest()
        == campaign.failure.minimization.report.trace_hash
    )
    result = json.loads(report.read_text())
    assert ("control_report" in result) == (control is not None)
    capsys.readouterr()
    assert main(["recheck", str(report), "--events", str(events), "--candidate-cmd", CONTROL]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "resolved"


def test_extract_refuses_output_aliases_and_bad_provenance_without_writes(tmp_path):
    evidence = tmp_path / "campaign"
    output = tmp_path / "out"
    payload = run_book_replay_campaign(Faulty, traces=1, events_per_trace=20).to_dict()
    evidence.write_text(json.dumps(payload))
    for collision in (evidence, output):
        assert (
            main(
                [
                    "extract",
                    str(evidence),
                    "--output",
                    str(collision),
                    "--events-output",
                    str(output),
                ]
            )
            == 2
        )
    payload["failure"]["minimized_trace_sha256"] = "bad"
    evidence.write_text(json.dumps(payload))
    assert (
        main(
            [
                "extract",
                str(evidence),
                "--output",
                str(tmp_path / "report"),
                "--events-output",
                str(output),
            ]
        )
        == 2
    )
    assert list(tmp_path.iterdir()) == [evidence]
