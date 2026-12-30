"""Optional Cargo checks for a generated project independent of its source tree."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tracebook.scaffold.rust import render

pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_RUST") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_RUST=1 to run the native build",
)

HELLO = {"type": "hello", "protocol": "tracebook.conformance", "protocol_version": 1}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("rust trial")
    for relative, content in render().items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


@pytest.fixture(scope="module")
def binary(project):
    subprocess.run(["cargo", "build", "--locked"], cwd=project, timeout=180, check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    return project / target / "debug/tracebook-adapter"


def session(binary, *frames, expected_exit=2):
    proc = subprocess.run(
        [binary],
        input="".join(json.dumps(frame) + "\n" for frame in frames),
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert proc.returncode == expected_exit, proc
    return [json.loads(line) for line in proc.stdout.splitlines()]


def test_shared_server_checks_protocol_before_native_code(binary):
    (error,) = session(binary, dict(HELLO, protocol_version=2))
    assert error["code"] == "PROTOCOL_ERROR"
    ready, error = session(binary, HELLO, {"type": "finish", "event_count": 2})
    assert ready["type"] == "ready" and ready["engine"]["language"] == "Rust"
    assert error["code"] == "PROTOCOL_ERROR"


def test_unfinished_project_never_observes_success(binary):
    ready, error = session(
        binary, HELLO, {"type": "event", "index": 1, "event": {"op": "clear", "symbol": "A"}}
    )
    assert ready["type"] == "ready"
    assert error["type"] == "error"
    assert error["code"] == "ADAPTER_ERROR"


@pytest.mark.parametrize(
    "config",
    [
        {"tick_size": "0"},
        {"quantity_decimal_places": 19},
        {"self_trade_policy": "CANCEL_RESTING"},
        {"matching_algorithm": "pro_rata"},
    ],
)
def test_unsupported_config_fails_before_ready(binary, config):
    (error,) = session(binary, dict(HELLO, config=config))
    assert error["code"] == "PROTOCOL_ERROR"
    assert next(iter(config)) in error["message"]


@pytest.mark.parametrize(
    "fields,problem",
    [
        ({"op": "new", "order_type": "MARKET"}, "MARKET"),
        ({"op": "new"}, "side"),
        ({"op": "cancel", "order_id": 2**64}, "order_id"),
        ({"op": "reduce", "quantity": 1e-13}, "quantity"),
        ({"op": "replace"}, "price or quantity"),
        ({"op": "bogus"}, "operation"),
    ],
)
def test_bad_commands_stop_before_submission(binary, fields, problem):
    event = {"symbol": "XYZ", "order_id": 1, **fields}
    _, error = session(binary, HELLO, {"type": "event", "index": 1, "event": event})
    assert error["code"] == "ADAPTER_ERROR"
    assert problem in error["message"]


def test_generated_checks_pin_each_missing_hook(project):
    result = subprocess.run(
        ["cargo", "test", "--locked", "--no-fail-fast"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode != 0, "an unfinished adapter cannot pass its own tests"
    assert "test result: ok." in result.stdout, result
    assert "set NAME in src/engine.rs" in result.stdout
    for hook in ("submit", "snapshot", "cancel", "reduce", "replace", "clear"):
        assert f"implement Book::{hook} in src/engine.rs" in result.stdout, result


@pytest.mark.parametrize(
    "fields,hook",
    [
        ({"op": "new", "side": "BUY", "price": 1, "quantity": 2}, "submit"),
        ({"op": "cancel"}, "cancel"),
        ({"op": "reduce", "quantity": 1}, "reduce"),
        ({"op": "replace", "price": 2}, "replace"),
        ({"op": "clear"}, "clear"),
    ],
)
def test_each_first_event_routes_to_its_specific_hook(binary, fields, hook):
    event = {"symbol": "ABC", "order_id": 1, **fields}
    _, error = session(binary, HELLO, {"type": "event", "index": 1, "event": event})
    assert error["code"] == "ADAPTER_ERROR"
    assert f'event 1 {fields["op"]} "ABC"' in error["message"]
    assert f"implement Book::{hook} in src/engine.rs" in error["message"]
