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


@pytest.mark.parametrize(
    ("kind", "field", "line"),
    [("jsonl", b"new.order_id", 6), ("csv", b"new.owner", 7)],
)
def test_exhaustion_neither_recycles_ids_nor_publishes_a_valid_prefix(
    tmp_path, monkeypatch, kind, field, line, capsysbinary
):
    from tracebook.recording import _identifiers

    monkeypatch.setattr(_identifiers, "MAX_IDENTIFIERS", 2)
    data = (EXAMPLE / ("commands." + kind)).read_bytes()
    if kind == "csv":
        # Keep two order IDs. Introduce a third owner on the sixth event.
        rows = data.splitlines(keepends=True)
        rows[6] = rows[6].replace(b",7,", b",0007,").replace(b"Desk-B", SECRET)
        data = b"".join(rows)
    else:
        data = data.replace(b'"7"', b'"' + SECRET + b'"')
    source = tmp_path / "input"
    source.write_bytes(data)
    destination = tmp_path / "result"
    args = [str(source), "--input-format", kind, *MAPPING]
    for action in ("check", "translate"):
        for output in ([], ["--output", str(destination)]):
            assert main(["record", action, *args, *output]) == 2
            failure = capsysbinary.readouterr()
            assert not failure.out and SECRET not in failure.err
            assert f"line {line}: ".encode() + field in failure.err
            assert b"2 distinct identifiers" in failure.err
            assert b"entire capture" in failure.err
            assert list(tmp_path.iterdir()) == [source]
