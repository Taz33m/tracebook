"""Render the optional C++ bridge without importing native build dependencies."""

from importlib.resources import files


def render() -> dict[str, bytes]:
    root = files(__name__).joinpath("project")
    project = {
        name.removesuffix(".in"): root.joinpath(name).read_bytes()
        for name in (
            "engine.hpp",
            "native.hpp",
            "bridge.cpp",
            "README.md",
            "_bridge.py.in",
            "_headers.py.in",
            "adapter.py.in",
            "test_engine.py.in",
            "units.py.in",
            "build.py.in",
            "requirements.txt",
        )
    }
    project[".gitignore"] = b"/_tracebook_cpp*.so\n/__pycache__/\n/.venv/\n"
    return project
