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
    capsys.readouterr()
    assert main(["record", "translate", source, "--mapping", str(proposal)]) == 2
    assert "review every variant" in capsys.readouterr().err.lower()
    reviewed = str(fixture / "reviewed.json")
    expected = fixture / "expected.jsonl"
    assert (
        main(["record", "check", source, "--mapping", reviewed, "--expected", str(expected)]) == 0
    )
    trace = tmp_path / "trace.jsonl"
    assert main(["record", "translate", source, "--mapping", reviewed, "--output", str(trace)]) == 0
    assert trace.read_bytes() == expected.read_bytes()
    assert main(["snapshot", str(trace)]) == 0


def test_scaffold_reads_native_shape_without_copying_raw_events_or_claiming_review(tmp_path):
    source = tmp_path / "orders.jsonl"
    source.write_text('{"action":"add","symbol":"PRIVATE_MARKET","seq":98632301}\n')
    out = tmp_path / "adapter"
    assert main(["scaffold", "go", str(out), "--from-recording", str(source)]) == 0
    draft = (out / "mapping.json").read_text()
    data = json.loads(draft)
    assert not data["reviewed"] and data["variants"][0]["op"] is None
    assert data["observations"]["rows"] == 1
    assert "PRIVATE_MARKET" not in draft and "98632301" not in draft
    assert (out / "engine.go").exists()


def test_ambiguous_native_sample_never_leaves_partial_adapter(tmp_path):
    path = tmp_path / "sample"
    path.write_text('{"code":"A","request":"B"}')
    out = tmp_path / "adapter"
    args = ["scaffold", "rust", str(out), "--from-recording", str(path)]
    assert main(args) == 2
    assert not out.exists()
    assert main([*args, "--operation-field", "/code"]) == 0


def test_recorded_operation_hints_link_to_real_hooks_without_interpolating_labels(tmp_path):
    source = tmp_path / "log"
    source.write_text('{"action":"ADD"}\n{"action":"REMOVE_when_weird()>"}\n')
    for lang, edit in (
        ("node", "engine.mjs"),
        ("rust", "src/engine.rs"),
        ("python", "engine.py"),
        ("go", "engine.go"),
    ):
        output = tmp_path / lang
        assert main(["scaffold", lang, str(output), "--from-recording", str(source)]) == 0
        guide = (output / "GETTING_STARTED.md").read_text()
        code = (output / edit).read_text()
        assert "Review mapping.json variant indexes 0" in code
        assert "| 1 | 1 | Review required |" in guide
        assert "weird" not in guide + code
        assert "weird" in (output / "mapping.json").read_text()


def test_reviewed_amendment_checks_scaled_remaining_quantity(tmp_path, capsys):
    folder = Path(__file__).parents[1] / "examples/recording"
    amend = (folder / "commands.jsonl").read_text().splitlines()[3]
    source = tmp_path / "amend.jsonl"
    for invalid in [0, -2]:
        row = json.loads(amend)
        row["order"]["size"] = invalid
        source.write_text(json.dumps(row))
        assert (
            main(["record", "translate", str(source), "--mapping", str(folder / "reviewed.json")])
            == 2
        )
        captured = capsys.readouterr()
        assert "expected a positive quantity" in captured.err and not captured.out


def test_csv_scaffold_retains_the_source_format_in_both_instructions(tmp_path):
    source = Path(__file__).parents[1] / "examples/recording/commands.csv"
    project = tmp_path / "go"
    assert (
        main(
            [
                "scaffold",
                "go",
                str(project),
                "--recording-format",
                "csv",
                "--from-recording",
                str(source),
                "--operation-field",
                "/Command",
            ]
        )
        == 0
    )
    instructions = (project / "GETTING_STARTED.md").read_text()
    assert instructions.count("commands.csv --input-format csv") == 2
    draft = json.loads((project / "mapping.json").read_text())
    assert draft["observations"]["rows"] == 7
    assert draft["operation_field"] == "/Command"
    assert not (project / "commands.csv").exists()
    assert main(["scaffold", "python", str(tmp_path / "other"), "--recording-format", "csv"]) == 2


def test_keep_local_capture_metadata_and_translations_out_of_new_commits(tmp_path):
    source = tmp_path / "commands"
    source.write_text('{"action":"add"}\n')
    for lang in ("node", "java", "cpp", "go", "rust", "python"):
        empty, recorded = tmp_path / (lang + "-empty"), tmp_path / lang
        assert main(["scaffold", lang, str(empty)]) == 0
        assert main(["scaffold", lang, str(recorded), "--from-recording", str(source)]) == 0
        original = empty / ".gitignore"
        rules = (recorded / ".gitignore").read_text().splitlines()
        assert {"/mapping.json", "/native.jsonl", "/recording-check.json"} <= set(rules)
        if original.exists():
            assert set(original.read_text().splitlines()) <= set(rules)


def test_mapping_loader_preserves_decimal_spelling_and_ignores_a_leading_bom(tmp_path):
    from tracebook.recording._files import mapping_file

    path = tmp_path / "native.json"
    encoded = b'{"tick":1.2300000000000000001}\r\n'
    path.write_bytes(b"\xef\xbb\xbf" + encoded)
    mapping, actual = mapping_file(path)
    assert str(mapping["tick"]) == "1.2300000000000000001"
    assert actual == encoded


FIXTURES = Path(__file__).parents[1] / "examples" / "recording"


def _reviewed(dest, lang="python", kind="jsonl"):
    mapping = "reviewed-csv.json" if kind == "csv" else "reviewed.json"
    return [
        "scaffold",
        lang,
        str(dest),
        "--from-recording",
        str(FIXTURES / ("commands." + kind)),
        "--recording-format",
        kind,
        "--reviewed-map",
        str(FIXTURES / mapping),
    ]


def test_preapproved_map_follows_real_quantity_semantics_instead_of_suggestions(tmp_path):
    for lang in ("node", "java", "cpp", "go", "rust", "python"):
        dest = tmp_path / lang
        assert main(_reviewed(dest, lang)) == 0
        instructions = (dest / "GETTING_STARTED.md").read_text().lower()
        assert "| 1 | removed | `reduce` |" in instructions
        assert "| 2 | remaining | `replace` |" in instructions
        assert "suggested hook" not in instructions
        report = json.loads((dest / "recording-check.json").read_text())
        assert report["events"] == 7 and not report["expected_trace_checked"]
        assert (dest / "mapping.json").read_bytes() == (FIXTURES / "reviewed.json").read_bytes()


def test_reviewed_starter_must_check_every_command_before_writing(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_bytes(
        (FIXTURES / "commands.jsonl").read_bytes() + b'{"header":{"action":"UNKNOWN"}}\n'
    )
    out = tmp_path / "adapter"
    args = _reviewed(out)
    assert main(args + ["--operation-field", "/op"]) == 2
    args[4] = str(path)
    assert main(args) == 2
    assert main([*args[:3], *args[-2:]]) == 2
    assert not out.exists()


def test_reviewed_starter_matches_csv_and_jsonl_against_the_same_external_trace(tmp_path):
    receipts = []
    for kind in ("csv", "jsonl"):
        dest = tmp_path / kind
        assert (
            main([*_reviewed(dest, kind=kind), "--expected", str(FIXTURES / "expected.jsonl")]) == 0
        )
        receipts.append((dest / "recording-check.json").read_bytes())
        assert "Matched the supplied normalized trace" in (dest / "GETTING_STARTED.md").read_text()
    assert receipts[0] == receipts[1]
    assert json.loads(receipts[0])["expected_trace_checked"]


def test_reject_non_independent_or_mismatched_replay_before_publishing(tmp_path, capsys):
    dest = tmp_path / "output"
    args = _reviewed(dest)
    assert main([*args, "--expected", args[4]]) == 2
    assert "independent" in capsys.readouterr().err
    partial = tmp_path / "partial.jsonl"
    partial.write_bytes((FIXTURES / "expected.jsonl").read_bytes().splitlines(keepends=True)[0])
    assert main([*args, "--expected", str(partial)]) == 2
    assert "event 2" in capsys.readouterr().err
    assert main([*args[:5], "--expected", str(partial)]) == 2
    assert not dest.exists()


def test_replaying_a_changed_capture_never_publishes_a_partial_result(tmp_path, capsys):
    out = tmp_path / "project"
    assert main(_reviewed(out)) == 0
    receipt = json.loads((out / "recording-check.json").read_bytes())
    source = tmp_path / "input"
    data = (FIXTURES / "commands.jsonl").read_bytes()
    source.write_bytes(data)
    capsys.readouterr()
    args = [
        "record",
        "translate",
        str(source),
        "--mapping",
        str(out / "mapping.json"),
        "--expect-trace",
    ]
    digest = receipt["trace_sha256"]
    assert main([*args, digest]) == 0
    assert capsys.readouterr().out.encode() == (FIXTURES / "expected.jsonl").read_bytes()
    source.write_bytes(data + data.splitlines(keepends=True)[-1])
    for invalid in [digest, "", digest[:-1], digest + "z"]:
        assert main([*args, invalid]) == 2
        assert not capsys.readouterr().out
        dest = out / "native.jsonl"
        assert main([*args, invalid, "--output", str(dest)]) == 2
        assert not dest.exists()


def test_generated_review_instructions_replay_the_pinned_bytes(tmp_path, monkeypatch, capsys):
    import shlex

    out = tmp_path / "app"
    assert main(_reviewed(out, "rust", "csv")) == 0
    monkeypatch.chdir(out)
    lines = Path("GETTING_STARTED.md").read_text().splitlines()
    check, translate = [line for line in lines if line.startswith("tracebook record")]
    assert "--expect-trace sha256:" in translate
    assert "tracebook run native.jsonl --candidate target/debug/tracebook-adapter" in lines
    for command in (check, translate):
        args = shlex.split(command)[1:]
        args[2] = str(FIXTURES / "commands.csv")
        assert main(args) == 0
    assert Path("native.jsonl").read_bytes() == (FIXTURES / "expected.jsonl").read_bytes()


def test_amend_is_legitimate_but_wrong_as_a_reduction(tmp_path, capsys):
    out = tmp_path / "checked"
    rules = json.loads((FIXTURES / "reviewed-csv.json").read_bytes())
    rules["variants"][2].update(op="reduce", quantity_mode="removed")
    wrong = tmp_path / "other.json"
    wrong.write_text(json.dumps(rules))
    args = [*_reviewed(out, "go", "csv")[:-1], str(wrong)]
    assert main([*args, "--expected", str(FIXTURES / "expected.jsonl")]) == 2
    assert "event 4: differs from expected fields op" in capsys.readouterr().err
    assert not out.exists()
    assert main(args) == 0
    assert "No independent trace was checked" in (out / "GETTING_STARTED.md").read_text()


def test_cpp_annotates_the_real_hook_and_runs_the_generated_bridge(tmp_path):
    out = tmp_path / "native c++"
    assert main(_reviewed(out, "cpp", "csv")) == 0
    header = (out / "engine.hpp").read_text()
    for i, hook in enumerate(("submit", "reduce", "replace", "cancel", "clear")):
        assert f"    // Review mapping.json variant indexes {i} here.\n    Reply {hook}(" in header
    guide = (out / "GETTING_STARTED.md").read_text()
    assert "python build.py" in guide
    assert "tracebook run native.jsonl --candidate python adapter.py" in guide


def test_historical_table_keeps_the_dialect_and_native_origin_in_the_review(tmp_path):
    from integrations.recording_trials.sessions import SESSIONS, reviewed_mapping

    source = tmp_path / "session.csv"
    source.write_text(
        "ordtype;uid;is_buy;qty;price;timestamp\n"
        "new;9;False;12;11.5;2019-05-23 10:01:11.456\n"
        "modif;9;;5;;2019-05-23 10:01:11.457\n"
    )
    original = reviewed_mapping(SESSIONS[0])
    rules = tmp_path / "rules"
    rules.write_text(json.dumps(original))
    out = tmp_path / "generated"
    assert (
        main(
            [
                "scaffold",
                "python",
                str(out),
                "--from-recording",
                str(source),
                "--recording-format",
                "csv-semicolon",
                "--reviewed-map",
                str(rules),
            ]
        )
        == 0
    )
    guide = (out / "GETTING_STARTED.md").read_text()
    assert guide.count("commands.csv --input-format csv-semicolon") == 2
    assert json.loads((out / "mapping.json").read_bytes()) == original
    receipt = json.loads((out / "recording-check.json").read_bytes())
    assert receipt["events_without_timestamp"] == 0
    assert receipt["operations"] == {"new": 1, "reduce": 1}


def test_java_uses_public_book_hooks_and_an_explicit_build_step(tmp_path):
    project = tmp_path / "Java starter"
    assert main(_reviewed(project, "java")) == 0
    code = (project / "Engine.java").read_text()
    for i, hook in enumerate(("submit", "reduce", "replace", "cancel", "clear")):
        assert (
            f"    // Review mapping.json variant indexes {i} here.\n    public Reply {hook}("
            in code
        )
    steps = (project / "GETTING_STARTED.md").read_text()
    assert "python build.py" in steps
    assert "tracebook run native.jsonl --candidate python adapter.py" in steps
