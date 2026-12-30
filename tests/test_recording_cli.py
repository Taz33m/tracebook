"""Use argparse registration without requiring a separately installed CLI."""

import argparse
import io
import json
import sys

import pytest

from tracebook.recording import RecordingError
from tracebook.recording.cli import add_commands, run


def record(*args):
    parser = argparse.ArgumentParser(prog="tracebook-conformance")
    add_commands(parser.add_subparsers(dest="command", required=True))
    namespace = parser.parse_args(["record", *map(str, args)])
    assert namespace.command == "record"
    return run(namespace)


def test_inspect_standard_input_and_output_preserve_machine_readability(monkeypatch, capsys):
    native = b'{"header":{"code":"C"},"sym":"private"}\n'
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(native)))
    assert record("inspect", "-", "--operation-field", "/header/code") == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["variants"][0]["value"] == "C"
    assert "private" not in out + err
    assert "Review every variant" in err


def test_inspect_ambiguous_file_reports_how_to_continue(tmp_path, capsys):
    path = tmp_path / "events"
    path.write_text('{"type":"L","action":"submit"}')
    output = tmp_path / "draft.json"
    assert record("inspect", path, "--output", output) == 0
    out, err = capsys.readouterr()
    assert not out
    assert "--operation-field" in err
    assert json.loads(output.read_bytes())["variants"] == []
    with pytest.raises(RecordingError, match="already exists"):
        record("inspect", path, "--output", path)
    assert path.read_text() == '{"type":"L","action":"submit"}'


def test_translate_round_trips_canonical_event_bytes(tmp_path, capsysbinary):
    from tracebook.conformance.model import canonical_event_jsonl_line
    from tracebook.events import load_market_events

    source = tmp_path / "capture"
    source.write_text('{"action":"clear","symbol":"München"}\n', encoding="utf-8")
    mapping = tmp_path / "mapping.json"
    events = tmp_path / "events.jsonl"
    assert record("inspect", source, "--output", mapping) == 0
    with pytest.raises(RecordingError, match="review every variant"):
        record("translate", source, "--mapping", mapping, "--output", events)
    assert not events.exists()
    reviewed = json.loads(mapping.read_bytes())
    reviewed["reviewed"] = True
    reviewed["variants"][0]["op"] = "clear"
    mapping.write_text(json.dumps(reviewed))
    assert record("translate", source, "--mapping", mapping, "--output", events) == 0
    [event] = load_market_events(events)
    assert event.symbol == "München"
    assert events.read_bytes() == canonical_event_jsonl_line(event)
    assert record("translate", source, "--mapping", mapping) == 0
    assert capsysbinary.readouterr().out == events.read_bytes()
    with source.open("ab") as handle:
        handle.write(b'{"action":"unknown"}\n')
    with pytest.raises(RecordingError, match="line 2: unmapped"):
        record("translate", source, "--mapping", mapping)
    assert capsysbinary.readouterr().out == b""


def test_ambiguous_mapping_json_rejected_before_opening_capture(tmp_path):
    mapping = tmp_path / "rules.json"
    mapping.write_text('{"reviewed":false,"reviewed":true}')
    with pytest.raises(RecordingError, match="mapping: duplicate JSON key"):
        record("translate", tmp_path / "missing", "--mapping", mapping)


def test_check_stdin_reports_only_counts_and_trace_identity(tmp_path, monkeypatch, capsys):
    mapping = tmp_path / "reviewed.json"
    mapping.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "reviewed": True,
                "operation_field": "/op",
                "variants": [{"value": "C", "op": "clear", "fields": {"symbol": "/product"}}],
            }
        )
    )
    native = b'{"op":"C","product":"PRIVATE"}'
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(native)))
    assert record("check", "-", "--mapping", mapping) == 0
    out, err = capsys.readouterr()
    assert not err
    assert "PRIVATE" not in out
    assert json.loads(out)["operations"] == {"clear": 1}


def test_check_uses_normalized_fixture_parser_and_redacts_broken_expected_data(tmp_path, capsys):
    from pathlib import Path

    example = Path(__file__).parents[1] / "examples" / "recording"
    args = [
        "check",
        example / "commands.jsonl",
        "--mapping",
        example / "reviewed.json",
        "--expected",
    ]
    assert record(*args, example / "expected.jsonl") == 0
    assert json.loads(capsys.readouterr().out)["expected_trace_checked"] is True
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"op":"private"}')
    with pytest.raises(RecordingError, match="cannot load --expected") as exc:
        record(*args, bad)
    assert "private" not in str(exc.value)
    assert not capsys.readouterr().out


def test_editable_template_omits_observations_but_preserves_review_requirements(tmp_path, capsys):
    capture = tmp_path / "native"
    capture.write_text('{"action":"add","order_id":2,"lots":3}')
    assert record("inspect", capture, "--mapping-only") == 0
    out, err = capsys.readouterr()
    template = json.loads(out)
    assert template["reviewed"] is False
    assert "observations" not in out
    assert "Review every variant" in err
    rule = template["variants"][0]
    assert rule["op"] is None and rule["quantity_mode"] is None
    assert rule["fields"]["quantity"] == {"path": "/lots", "scale": None}
    capture.write_text('{"a":"NEW"}')
    with pytest.raises(RecordingError, match="--operation-field"):
        record("inspect", capture, "--mapping-only")
    assert not capsys.readouterr().out


def test_explicit_csv_cli_from_file_and_stdin_round_trips_via_approved_template(
    tmp_path, monkeypatch, capsys
):
    native = tmp_path / "capture.csv"
    native.write_bytes(b'\xef\xbb\xbfMsgType,Symbol\r\n01,"BTC,USD"\r\n')
    with pytest.raises(RecordingError, match="invalid JSON"):
        record("inspect", native)
    assert record("inspect", native, "--input-format", "csv", "--mapping-only") == 0
    draft = json.loads(capsys.readouterr().out)
    assert draft["variants"][0]["value"] == "01"
    draft["variants"][0]["op"] = "clear"
    draft["reviewed"] = True
    mapping = tmp_path / "rules.json"
    mapping.write_text(json.dumps(draft))
    events = tmp_path / "orders.jsonl"
    options = ["--input-format", "csv", "--mapping", mapping]
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(native.read_bytes())))
    assert record("translate", "-", *options, "--output", events) == 0
    assert json.loads(events.read_bytes())["symbol"] == "BTC,USD"
    assert record("check", native, *options, "--expected", events) == 0
    assert json.loads(capsys.readouterr().out)["expected_trace_checked"] is True


def test_no_csv_output_prefix_on_a_truncated_last_record(tmp_path, capsys):
    native = tmp_path / "capture"
    native.write_text("op,symbol\nclear,X\nclear")
    mapping = tmp_path / "reviewed.json"
    mapping.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "operation_field": "/op",
                "reviewed": True,
                "variants": [{"value": "clear", "op": "clear", "fields": {"symbol": "/symbol"}}],
            }
        )
    )
    with pytest.raises(RecordingError, match="line 3: expected 2 CSV columns"):
        record("translate", native, "--input-format", "csv", "--mapping", mapping)
    assert not capsys.readouterr().out


@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink", "stdin"])
def test_check_cannot_claim_fixture_evidence_from_a_recording_alias(
    tmp_path, monkeypatch, capsys, alias
):
    source = tmp_path / "source.csv"
    source.write_text("op,symbol\nclear,X")
    expected = tmp_path / "expected.csv"
    if alias == "hardlink":
        expected.hardlink_to(source)
    elif alias == "symlink":
        expected.symlink_to(source)
    else:
        expected = source
    with source.open() as stream:
        if alias == "stdin":
            monkeypatch.setattr(sys, "stdin", stream)
        with pytest.raises(RecordingError, match="--expected must be independent"):
            record(
                "check",
                "-" if alias == "stdin" else source,
                "--input-format",
                "csv",
                "--mapping",
                tmp_path / "mapping.json",
                "--expected",
                expected,
            )
    assert not capsys.readouterr().out


def test_existing_hard_link_cannot_replace_a_mapping_file(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("op,symbol\nclear,X")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "operation_field": "/op",
                "reviewed": True,
                "variants": [{"value": "clear", "op": "clear", "fields": {"symbol": "/symbol"}}],
            }
        )
    )
    original = mapping.read_bytes()
    alias = tmp_path / "export.jsonl"
    alias.hardlink_to(mapping)
    with pytest.raises(RecordingError, match="already exists"):
        record(
            "translate", source, "--input-format", "csv", "--mapping", mapping, "--output", alias
        )
    assert mapping.read_bytes() == original


def test_reviewed_file_accepts_editor_bom_without_weakening_duplicate_key_checks(tmp_path, capsys):
    from codecs import BOM_UTF8

    capture = tmp_path / "commands.csv"
    capture.write_text("op,symbol\nclear,BTC", encoding="utf-8-sig")
    mapping = tmp_path / "mapping.json"
    text = json.dumps(
        {
            "schema_version": 1,
            "operation_field": "/op",
            "reviewed": True,
            "variants": [{"value": "clear", "op": "clear", "fields": {"symbol": "/symbol"}}],
        }
    )
    mapping.write_text(text, encoding="utf-8-sig")
    args = ["translate", capture, "--input-format", "csv", "--mapping", mapping]
    assert record(*args) == 0
    assert json.loads(capsys.readouterr().out)["symbol"] == "BTC"
    mapping.write_bytes(BOM_UTF8 + mapping.read_bytes())
    with pytest.raises(RecordingError, match="mapping: invalid JSON"):
        record(*args)
    mapping.write_text(
        text.replace('"reviewed": true', '"reviewed": false, "reviewed": true'),
        encoding="utf-8-sig",
    )
    with pytest.raises(RecordingError, match="mapping: duplicate"):
        record(*args)
    assert not capsys.readouterr().out


def test_stdin_file_descriptor_uses_the_same_missing_fixture_diagnostic(tmp_path, monkeypatch):
    import sys
    from tracebook.recording._files import expected_events

    path = tmp_path / "redirected"
    path.write_text('{"event":1}')
    with path.open() as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        with pytest.raises(RecordingError, match="independent"):
            expected_events("-", path)
        with pytest.raises(RecordingError, match="normalized replay fixture"):
            list(expected_events("-", tmp_path / "missing.jsonl"))


def test_cli_uses_explicit_semicolon_selection_at_each_step(tmp_path, capsys):
    source = tmp_path / "orders"
    source.write_text('op;symbol\nclear;"X,Y"\n')
    options = ["--input-format", "csv-semicolon"]
    assert record("inspect", source, *options) == 0
    draft = json.loads(capsys.readouterr().out)
    draft["reviewed"] = True
    draft["variants"][0]["op"] = "clear"
    rules = tmp_path / "reviewed.json"
    rules.write_text(json.dumps(draft))
    assert record("translate", source, *options, "--mapping", rules) == 0
    expected = tmp_path / "events.jsonl"
    expected.write_text(capsys.readouterr().out)
    assert json.loads(expected.read_bytes())["symbol"] == "X,Y"
    assert record("check", source, *options, "--mapping", rules, "--expected", expected) == 0
    assert json.loads(capsys.readouterr().out)["expected_trace_checked"] is True
