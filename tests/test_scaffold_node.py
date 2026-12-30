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
