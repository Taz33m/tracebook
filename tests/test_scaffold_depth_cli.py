"""Reuse the shared argument builder and process factory at the public command boundary."""

import argparse
import json
import sys

import pytest

from tracebook.conformance.cli import _add_candidate_arguments, _candidate_factory
from tracebook.scaffold import depth


def invoke(*args):
    parser = argparse.ArgumentParser()
    _add_candidate_arguments(depth.register(parser.add_subparsers(dest="command")))
    parsed = parser.parse_args(["probe-depth", *map(str, args)])
    return depth.run(parsed, _candidate_factory(parsed))


CONTROL = ("--candidate", sys.executable, "-m", "integrations.adapter_depth.control")


def test_explicit_success_reports_all_four_queues_and_writes_nothing(tmp_path, capsys):
    target = tmp_path / "result.jsonl"
    assert invoke("--json", "--levels", "4", "--orders", "7", "--save-trace", target, *CONTROL) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["first_failure"] is None and not target.exists()
    assert [r["last_pass"] for r in report["checks"]] == [4, 4, 7, 7]
    assert report["passed"] == 4 and report["errors"] == report["different"] == 0


def test_command_reaches_the_real_process_and_saves_only_failure_prefix(tmp_path, capsys):
    target = tmp_path / "short.jsonl"
    assert invoke("--save-trace", target, "--json", *CONTROL, "--orders", "3") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["first_failure"]["name"] == "bids-orders"
    assert report["first_failure"]["path"] == str(target)
    assert report["different"] == 2 and report["errors"] == 0
    assert len(target.read_text().splitlines()) == 4


def test_command_reports_operational_failure_and_no_trace_for_failed_start(tmp_path, capsys):
    target = tmp_path / "unwritten.jsonl"
    assert invoke("--save-trace", target, "--candidate", tmp_path / "missing") == 2
    text = capsys.readouterr().out
    assert "Adapter failure during start" in text and "No failing sequence to save" in text
    assert not target.exists()


def test_command_validates_destination_before_creating_a_process(tmp_path):
    marker = tmp_path / "started"
    output = tmp_path / "exists.ndjson"
    output.touch()
    with pytest.raises(ValueError, match="already exists"):
        invoke(
            "--save-trace",
            output,
            "--candidate",
            sys.executable,
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
            marker,
        )
    assert not marker.exists()


def test_replay_instructions_handle_spaces_and_never_echo_candidate_arguments(tmp_path, capsys):
    import shlex

    target = tmp_path / "the book's depth.jsonl"
    assert (
        invoke("--levels", 4, "--orders", 1, "--save-trace", target, *CONTROL, "--levels", 3) == 1
    )
    output = capsys.readouterr().out
    line = next(row.strip() for row in output.splitlines() if "tracebook run" in row)
    assert shlex.split(line) == ["tracebook", "run", str(target)]
    assert "per-event snapshot reads" in output
    assert "tracebook probe-depth --levels 4 --orders 1" in output
    assert "integrations.adapter_depth.control" not in output
