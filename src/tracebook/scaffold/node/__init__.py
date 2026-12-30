"""Render the dependency-free Node.js project without invoking Node or npm."""

from importlib.resources import files


def render() -> dict[str, bytes]:
    source = files(__name__).joinpath("project")
    project = {
        name: source.joinpath(name).read_bytes()
        for name in (
            "README.md",
            "engine.mjs",
            "integer.mjs",
            "adapter.mjs",
            "session.mjs",
            "observe.mjs",
            "command.mjs",
            "grid.mjs",
            "wire.mjs",
            "checks.test.mjs",
            "reply.mjs",
            "types.d.ts",
        )
    }
    project[".gitignore"] = b"/node_modules/\n"
    return project
