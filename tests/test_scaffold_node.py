"""The Node renderer must work even on hosts without a JS runtime."""

from tracebook.scaffold.node import render


def test_node_render_is_repeatable_and_keeps_dependencies_local():
    project = render()
    assert project == render()
    assert b"/node_modules/" in project[".gitignore"]
    assert b"node --check engine.mjs" in project["README.md"]
    assert all("/" not in path for path in project)
    assert "package.json" not in project


def test_node_recording_anchors_identify_typed_operations():
    files = render()
    engine = files["engine.mjs"].decode()
    types = files["types.d.ts"].decode()
    for hook in ("submit", "cancel", "reduce", "replace", "clear", "snapshot"):
        assert engine.count(f"  {hook}(") == 1
        assert f"  {hook}(" in types
        assert f"implement {hook}" in engine


def test_node_trial_mapping_checks_against_an_independent_journal_trace():
    import json
    from pathlib import Path

    from tracebook.events import iter_market_events
    from tracebook.scaffold.recording import recording_files

    folder = Path(__file__).parents[1] / "integrations/scaffold_node/recording"
    data = recording_files(
        folder / "commands.jsonl",
        None,
        "jsonl",
        folder / "reviewed.json",
        expected=iter_market_events(folder / "expected.jsonl"),
    )
    report = json.loads(data["recording-check.json"])
    assert report["expected_trace_checked"]
    assert report["operations"] == {"new": 2, "replace": 2, "cancel": 1}
    assert report["events_without_timestamp"] == 0
    assert f"--expect-trace {report['trace_sha256']}" in (folder.parent / "README.md").read_text()


def test_node_guide_names_the_actual_candidate_hook_files_and_first_command():
    import re

    project = render()
    guide = project["README.md"].decode()
    for hook in ("submit", "cancel", "replace", "reduce", "clear", "snapshot"):
        assert f"| `{hook}` |" in guide
    for link in re.findall(r"\]\(([^)]+)\)", guide):
        assert link == "GETTING_STARTED.md" or link in project
    assert "tracebook run checks/limit.jsonl --candidate node adapter.mjs" in guide
    assert "tracebook doctor . --candidate node adapter.mjs" in guide
    assert "node --test --test-name-pattern=cancel checks.test.mjs" in guide
