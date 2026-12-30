"""The Java templates are usable without an installed JVM or bridge."""

from tracebook.scaffold.java import render


def test_java_renderer_returns_only_sources_and_build_instructions():
    project = render()
    assert project == render()
    assert project["requirements.txt"] == b"JPype1==1.6.0\n"
    assert b"/adapter.jar" in project[".gitignore"]
    assert not any(path.endswith((".in", ".class", ".jar")) for path in project)
    for filename, content in project.items():
        if filename.endswith(".py"):
            compile(content, filename, "exec")


def test_coral_checkouts_require_both_revision_and_contents(tmp_path, monkeypatch):
    import pytest

    from integrations.scaffold_java import coral

    monkeypatch.setattr(coral.shutil, "which", lambda name: name)
    for pin in coral.PINS:
        (tmp_path / pin.folder / "src/main/java").mkdir(parents=True)
        monkeypatch.setattr(coral.subprocess, "check_output", lambda *args, **kwargs: "wrong")
        with pytest.raises(ValueError, match=f"{pin.folder} requires commit"):
            pin.verify(tmp_path)
        monkeypatch.setattr(coral.subprocess, "check_output", lambda *args, **kwargs: pin.revision)
        with pytest.raises(ValueError, match=f"{pin.folder} Java sources differ"):
            pin.verify(tmp_path)


def test_java_guide_lists_every_typed_operation_and_correct_launchers():
    files = render()
    guide = files["README.md"].decode()
    source = files["Engine.java"].decode()
    for operation in ("submit", "cancel", "reduce", "replace", "clear"):
        assert source.count(f"    public Reply {operation}(") == 1
        assert f"`{operation}`" in guide
    assert "java -cp adapter.jar starter.Checks cancel" in guide
    assert "tracebook doctor . --candidate python adapter.py" in guide
