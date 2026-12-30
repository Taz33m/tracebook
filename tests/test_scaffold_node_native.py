"""Run the generated ESM project with Node 24+. No npm install required."""

import os
from pathlib import Path
import subprocess

import pytest

from tracebook.scaffold.node import render

pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_NODE") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_NODE=1 with Node.js 24+",
)


@pytest.fixture
def project(tmp_path):
    for name, data in render().items():
        (tmp_path / name).write_bytes(data)
    return tmp_path


def node(project: Path, *args: str, stdin: str = "", status: int = 0):
    result = subprocess.run(
        ["node", *args], cwd=project, text=True, capture_output=True, input=stdin, timeout=10
    )
    assert result.returncode == status, result.stdout + result.stderr
    return result


def evaluate(project, script):
    return node(
        project, "--input-type=module", "-e", "import assert from 'node:assert/strict';\n" + script
    )


def test_unbound_checks_exercise_each_hook_and_identity_separately(project):
    for path in project.glob("*.mjs"):
        node(project, "--check", path.name)
    report = node(project, "--test", "checks.test.mjs", status=1).stdout
    assert "set identity.name" in report
    for hook in ("submit", "cancel", "reduce", "replace", "clear", "snapshot"):
        assert f"implement {hook}" in report
    only = node(project, "--test", "--test-name-pattern=cancel", "checks.test.mjs", status=1)
    assert "implement cancel" in only.stdout
    assert "implement submit" not in only.stdout


def test_applied_without_native_cancellation_fails(project):
    path = project / "engine.mjs"
    text = path.read_text().replace("cancel(id, at) {", "cancel(id, at) { return applied();")
    path.write_text(text)
    result = node(project, "--test", "--test-name-pattern=cancel", "checks.test.mjs", status=1)
    assert "ORDER_NOT_ACTIVE" in result.stdout


def test_wire_preserves_source_tokens_and_rejects_collapsed_fields(project):
    evaluate(
        project,
        r"""
        import { decode, encode, ProtocolError } from './wire.mjs';
        const frame = decode('{"id":9007199254740993,"size":1.23000000000000001e-2,"s":"a:b"}');
        assert.equal(frame.id, 9007199254740993n);
        assert.equal(frame.size.source, '1.23000000000000001e-2');
        assert.equal(encode({ id: frame.id, owner: -frame.id }),
                     '{"id":9007199254740993,"owner":-9007199254740993}');
        const escaped = 'a":\\b';
        assert.equal(decode(encode({ escaped })).escaped, escaped);
        for (const raw of ['{"id":0,"id":2}', '{"event":{"id":1,"i\\u0064":2}}',
                           'true', 'null', '42', '{}{}', '[]', '{"n":1e555}']) {
          assert.throws(() => decode(raw), ProtocolError);
        }
        """,
    )
