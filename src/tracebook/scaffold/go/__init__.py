"""Standalone Go module for a Tracebook protocol v1 candidate."""

from importlib.resources import files

_RESOURCES = (
    "README.md",
    "go.mod",
    "command.go",
    "command_test.go",
    "config.go",
    "config_test.go",
    "decode.go",
    "decode_test.go",
    "digest.go",
    "engine.go",
    "engine_test.go",
    "event.go",
    "event_test.go",
    "fifo.go",
    "fifo_test.go",
    "grid.go",
    "grid_test.go",
    "hooks.go",
    "main.go",
    "main_test.go",
    "queue.go",
    "queue_test.go",
    "request.go",
    "request_test.go",
    "result.go",
    "result_test.go",
    "state.go",
    "state_test.go",
)


def render() -> dict[str, bytes]:
    """Return a fresh project, failing on any missing packaged resource."""
    package = files(__name__)
    return {name: package.joinpath(name).read_bytes() for name in _RESOURCES}
