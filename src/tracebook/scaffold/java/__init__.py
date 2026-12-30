"""Render the standalone Java project without importing JPype or starting a JVM."""

from importlib.resources import files


def render() -> dict[str, bytes]:
    source = files(__name__).joinpath("project")
    output = {
        name.removesuffix(".in"): source.joinpath(name).read_bytes()
        for name in (
            "README.md",
            "Book.java",
            "Checks.java",
            "Engine.java",
            "Grid.java",
            "build.py.in",
            "_project.py.in",
            "_pin.py.in",
            "adapter.py.in",
            "requirements.txt",
        )
    }
    output[".gitignore"] = (
        b"/adapter.jar\n/.tracebook-sources.json\n/__pycache__/\n/.venv/\n/lib/*.jar\n"
    )
    return output
