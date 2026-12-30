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
    generate_book_replay_trace,
    run_book_replay,
    read_book_replay_evidence,
    recheck_book_replay,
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
