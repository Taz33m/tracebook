import json
from pathlib import Path

from tracebook.conformance.cli import main


def test_recording_roundtrip_through_shared_parser(tmp_path, capsys):
    fixture = Path(__file__).parents[1] / "examples" / "recording"
    source = str(fixture / "commands.jsonl")
    proposal = tmp_path / "proposal.json"
    assert (
        main(
            [
                "record",
                "inspect",
                source,
                "--operation-field",
                "/header/action",
                "--output",
                str(proposal),
            ]
        )
        == 0
    )
    assert json.loads(proposal.read_bytes())["reviewed"] is False
    assert main(["record", "translate", source, "--mapping", str(proposal)]) == 2
    assert "review" in capsys.readouterr().err.lower()
    reviewed = str(fixture / "reviewed.json")
    expected = fixture / "expected.jsonl"
    assert (
        main(["record", "check", source, "--mapping", reviewed, "--expected", str(expected)]) == 0
    )
    trace = tmp_path / "trace.jsonl"
    assert main(["record", "translate", source, "--mapping", reviewed, "--output", str(trace)]) == 0
    assert trace.read_bytes() == expected.read_bytes()
    assert main(["snapshot", str(trace)]) == 0
