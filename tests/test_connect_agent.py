"""The agent can propose data. The verifier independently decides what it proves."""

import argparse
import json
import os
import shlex
import sys

import pytest

from tracebook.agent import cli, native
from tracebook.agent.case import LIMIT, build, encode, validate
from tracebook.conformance.cli import short_main
from tracebook.recording import demo


def run(*args):
    return short_main(["agent", *map(str, args)])


def answer(case):
    reply = {
        "case_id": case["case_id"],
        "artifact_type": "tracebook.agent_reply",
        "schema_version": 1,
        "task": case["task"],
        "findings": {},
    }
    for name, report in case["captures"].items():
        reply["findings"][name] = {
            "source_sha256": report["source_sha256"],
            "observations": report["observations"],
            "inconsistent_observations": report["inconsistent_observations"],
            "first_line": report["examples"][0]["line"] if report["examples"] else None,
            "violations": report["violations"],
        }
    if case["task"] == "regression":
        reply["proposal"] = {"offered": 8, "total": 9, "display": 1}
    return reply


def test_scoped_case_custom_control_and_refresh(tmp_path, capsys, monkeypatch):
    path = tmp_path / "private name"
    path.write_bytes(b"\n" + demo._read("affected"))
    control = tmp_path / "control"
    control.write_bytes(demo._read("control"))
    flags = [
        "--input",
        path,
        "--revision",
        "a" * 40,
        "--control",
        control,
        "--control-revision",
        "b" * 40,
        "--task",
        "review",
    ]
    assert run("export", *flags) == 0
    raw = capsys.readouterr().out
    assert all(
        k not in raw for k in ("order_id", "symbol", "session", "first_peak", "private name")
    )
    case = json.loads(raw)
    report = case["captures"]["affected"]
    assert report["examples"][0]["line"] == 3
    assert report["inconsistent_observations"] == 3
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case)))
    assert run("verify", reply, *flags) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope"] == "recorded_observations" and result["native_runs"] == []
    assert run("verify", reply, *flags, "--run-native") == 2
    assert run("verify", reply, *flags, "--include-rows") == 2
    assert run("verify", reply, *flags, "--revision", "c" * 40) == 2
    assert run("verify", reply, *flags, "--task", "explain") == 2
    control.write_bytes(control.read_bytes() + b"\n")
    assert run("verify", reply, *flags) == 2
    monkeypatch.setattr(
        "tracebook.agent.server.serve", lambda _: pytest.fail("started MCP with a stale case")
    )
    assert run("serve", *flags, "--expect", case["case_id"]) == 2
    assert "case changed since connection setup" in capsys.readouterr().err


def test_source_checkout_without_distribution_metadata(monkeypatch):
    def missing(name):
        raise native.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(native.metadata, "files", missing)
    assert build()["origin"]["recipe_sha256"] == native.recipe()
    assert b"agent_refill" in native.render(4)


def test_no_fabricated_control_or_origin(tmp_path):
    path = tmp_path / "one"
    path.write_bytes(demo._read("geseq"))
    case = build(path, "d" * 40)
    assert case["task"] == "explain"
    assert list(case["captures"]) == ["affected"]
    assert validate(case, encode(answer(case)))["findings"]["affected"]["first_line"] is None
    for flags in (
        ["--revision", "a" * 40],
        ["--input", path],
        ["--input", path, "--revision", "abcdef0"],
    ):
        assert run("export", *flags) == 2
    for flags in (["--control", path], ["--task", "review"], ["--task", "regression"]):
        assert run("export", "--input", path, "--revision", "a" * 40, *flags) == 2
    path.write_bytes(b"x" * (LIMIT + 1))
    with pytest.raises(ValueError, match="smaller"):
        build(path, "a" * 40)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(case_id="other"),
        lambda r: r.update(schema_version=True),
        lambda r: r.update(command="go test"),
        lambda r: r.update(native_runs=[{}]),
        lambda r: r["findings"].pop("control"),
        lambda r: r["findings"]["control"].update(inconsistent_observations=False),
        lambda r: r["findings"]["affected"].update(first_line=3),
        lambda r: r["findings"]["affected"].update(violations={}),
        lambda r: r["proposal"].update(offered=65, total=66),
        lambda r: r["proposal"].update(offered=4.0, total=5),
        lambda r: r["proposal"].update(total=8),
        lambda r: r["proposal"].update(display=True),
        lambda r: r["proposal"].update(code="package main"),
    ],
)
def test_untrusted_replies_never_execute_or_publish(tmp_path, monkeypatch, mutation):
    def forbidden(*args):
        pytest.fail("invalid input reached the native runner")

    monkeypatch.setattr(native, "run", forbidden)
    reply = answer(build())
    mutation(reply)
    src = tmp_path / "reply"
    src.write_bytes(encode(reply))
    out = tmp_path / "out"
    assert run("verify", src, "--run-native", "--output", out) == 2
    assert not out.exists()


@pytest.mark.parametrize(
    "raw", [b"[]", b"\xff", b"{", b'{"x":1,"x":2}', b"[" * 3000, b"1" * (LIMIT + 1)]
)
def test_invalid_json_rejected(raw):
    with pytest.raises(ValueError):
        validate(build(), raw)


def test_public_reply_preview_and_exclusive_files(tmp_path):
    case = build()
    assert case == build()
    assert case["captures"]["affected"]["source_sha256"] == "sha256:" + demo._DIGESTS["affected"]
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case)))
    go = tmp_path / "regression_test.go"
    receipt = tmp_path / "record"
    assert run("verify", reply, "--test-out", go, "--output", receipt) == 0
    assert b'{"agent_refill", 8, 9, 1}' in go.read_bytes()
    data = json.loads(receipt.read_bytes())
    assert data["native_runs"] == [] and data["test_sha256"] == native.digest(go.read_bytes())
    assert run("export", "--output", go) == 2
    assert run("skill", tmp_path) == 0
    assert (tmp_path / "tracebook/SKILL.md").is_file()
    assert (tmp_path / "tracebook/agents/openai.yaml").is_file()
    assert run("skill", tmp_path) == 2


def test_local_configuration_panel_and_disclosure(tmp_path, capsys):
    hostile = "</script><script>throw 0</script>"
    path = tmp_path / "single's file.jsonl"
    obj = json.loads(demo._read("affected").splitlines()[1])
    path.write_bytes(encode({**obj, "symbol": hostile}).replace(b"\n", b"") + b"\n")
    flags = ["--input", path, "--revision", "e" * 40, "--include-rows"]
    assert run("connect", *flags, "--format", "html") == 0
    html = capsys.readouterr().out
    assert hostile not in html
    views = json.loads(html.split('id="payload">')[1].split("</script>")[0])
    assert list(views) == ["explain"]
    view = views["explain"]
    assert hostile in view["packet"]["captures"]["affected"]["jsonl"]
    for command in (view["launch"], view["verify"]):
        assert str(path) in shlex.split(command)
        assert view["packet"]["case_id"] in shlex.split(command)
    assert run("connect", *flags) == 0
    server = json.loads(capsys.readouterr().out)["mcpServers"]["tracebook"]
    assert server["command"] == sys.executable
    shown = view["settings"]["mcpServers"]["tracebook"]
    assert shown["command"] == "tracebook"
    assert shown["args"] == server["args"][server["args"].index("agent") :]
    assert view["packet"]["case_id"] in server["args"]
    assert run("connect", "--format", "codex") == 0
    assert "[mcp_servers.tracebook]" in capsys.readouterr().out


def test_public_panel_keeps_this_computer_off_the_page(capsys):
    assert run("connect", "--format", "html") == 0
    html = capsys.readouterr().out
    for private in (sys.executable, sys.prefix, str(cli._ROOT), os.path.expanduser("~")):
        assert private not in html
    assert html.count("url(data:font/woff2;base64,") == 2
    views = json.loads(html.split('id="payload">')[1].split("</script>")[0])
    assert views["regression"]["launch"] == "tracebook agent connect --launch codex"
    assert views["review"]["launch"] == "tracebook agent connect --launch codex --task review"
    for task, view in views.items():
        args = cli_args(view["verify"].splitlines()[0])
        assert args.mode == "verify" and (args.task or "regression") == task
        args = cli_args(
            shlex.join(["tracebook", *view["settings"]["mcpServers"]["tracebook"]["args"]])
        )
        assert args.mode == "serve" and args.expect == view["packet"]["case_id"]


def cli_args(command):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())
    return parser.parse_args(shlex.split(command)[1:])


def test_one_session_client_launch(monkeypatch, tmp_path):
    launched = []
    monkeypatch.setattr(cli, "find_spec", lambda *args: True)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/codex")

    def capture(client, argv):
        launched.extend(argv)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", capture)
    with pytest.raises(SystemExit):
        run("connect", "--launch", "codex")
    assert launched[0] == "/usr/bin/codex"
    assert [arg.split("=")[0] for arg in launched[2:5:2]] == [
        "mcp_servers.tracebook.command",
        "mcp_servers.tracebook.args",
    ]
    assert build()["case_id"] in launched[-1]
    assert run("connect", "--launch", "codex", "--output", tmp_path / "tmp") == 2


def test_changed_native_output_or_ordinary_build_failure_is_not_red():
    data = demo._read("affected")
    extra = json.loads(data.splitlines()[1])
    extra.update(session="agent_refill", total=5, filled=4)
    with pytest.raises(ValueError, match="outcomes"):
        native._check("", False, data + json.dumps(extra).encode() + b"\n", 4)
    with pytest.raises(ValueError, match="observations"):
        native._check("", True, data, 4)
    with pytest.raises(ValueError, match="size"):
        native.render(65)
