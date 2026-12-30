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
