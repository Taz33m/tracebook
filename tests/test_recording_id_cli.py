"""The CLI compares normalized reference structure without revealing private ID values."""

import json
from pathlib import Path

import pytest

from tracebook.conformance.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/recording/ids"
MAPPING = ["--mapping", str(EXAMPLE / "reviewed.json")]
FIXTURE = EXAMPLE / "expected.jsonl"
SECRET = b"private-client-7000"


def _checked(source, capsysbinary):
    assert main(["record", "check", str(source), *MAPPING, "--expected", str(FIXTURE)]) == 0
    output = capsysbinary.readouterr()
    assert not output.err and SECRET not in output.out
    return json.loads(output.out)


def test_trace_binds_equality_pattern_and_cannot_detect_bijective_renaming(tmp_path, capsysbinary):
    commands = EXAMPLE / "commands.jsonl"
    checked = _checked(commands, capsysbinary)
    renamed = tmp_path / "input"
    data = commands.read_bytes().replace(b"0007", SECRET).replace(b"Desk-A", SECRET)
    renamed.write_bytes(data)
    assert _checked(renamed, capsysbinary) == checked
    pinned = [
        "record",
        "translate",
        str(renamed),
        *MAPPING,
        "--expect-trace",
        checked["trace_sha256"],
    ]
    assert main(pinned) == 0
    assert capsysbinary.readouterr().out == FIXTURE.read_bytes()

    # Only the final cancel now refers to an unseen order.
    prefix, token, suffix = data.rpartition(SECRET)
    renamed.write_bytes(prefix + token + b"-extra" + suffix)
    for args, diagnostic in [
        (
            ["record", "check", str(renamed), *MAPPING, "--expected", str(FIXTURE)],
            b"event 10: differs from expected fields order_id at line 10",
        ),
        (pinned, b"trace differs from checked translation"),
    ]:
        assert main(args) == 2
        failure = capsysbinary.readouterr()
        assert diagnostic in failure.err
        assert SECRET not in failure.err and not failure.out


@pytest.mark.parametrize("kind", ["jsonl", "csv"])
def test_drafts_and_errors_retain_no_identifier_samples(tmp_path, kind, capsysbinary):
    source = tmp_path / "commands"
    data = (EXAMPLE / ("commands." + kind)).read_bytes()
    source.write_bytes(data.replace(b"0007", SECRET).replace(b"Desk-B", SECRET + b" "))
    native = [str(source), "--input-format", kind]
    for opts in ([], ["--mapping-only"]):
        assert main(["record", "inspect", *native, *opts]) == 0
        draft = capsysbinary.readouterr()
        assert SECRET not in draft.out + draft.err
        assert "identifiers" not in json.loads(draft.out)
    for action in ("check", "translate"):
        assert main(["record", action, *native, *MAPPING]) == 2
        failure = capsysbinary.readouterr()
        assert b"new.owner (/participantId)" in failure.err
        assert b"surrounding whitespace" in failure.err
        assert SECRET not in failure.err and not failure.out
