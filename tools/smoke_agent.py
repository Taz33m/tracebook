"""Exercise installed entry points and the MCP wire protocol outside the checkout."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path
from typing import Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ADAPTER = Path(__file__).resolve().parents[1] / "tests/fixtures/priority_adapter.py"
CLI = [sys.executable, "-I", "-m", "tracebook.conformance.cli", "agent"]


def check(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(label)


async def exchange(config: dict, exported: dict, reply: dict) -> None:
    async with stdio_client(StdioServerParameters(**config)) as pipes:
        async with ClientSession(*pipes) as session:
            hello = await session.initialize()
            check(hello.serverInfo.name == "Tracebook", "unexpected MCP peer")
            tools = (await session.list_tools()).tools
            check({t.name for t in tools} == {"get_case", "check_reply"}, "tool set")
            check(all(t.annotations and t.annotations.readOnlyHint for t in tools), "writable")
            resources = (await session.list_resources()).resources
            check(
                len(resources) == 1 and str(resources[0].uri) == "tracebook://case/current", "scope"
            )
            capture = await session.read_resource(resources[0].uri)
            check(json.loads(getattr(capture.contents[0], "text")) == exported, "resource")
            result = await session.call_tool("get_case", {})
            check(json.loads(getattr(result.content[0], "text")) == exported, "packet")
            for value, wanted in ((reply, True), ({**reply, "case_id": "stale"}, False)):
                checked = await session.call_tool("check_reply", {"reply_json": json.dumps(value)})
                verdict = json.loads(getattr(checked.content[0], "text"))
                check(verdict["matches"] is wanted and not verdict.get("native_run"), "reply")


def order(number: int, side: str, quantity: int) -> dict:
    return dict(
        op="new", symbol="X", order_id=number, side=side, quantity=quantity, price=100, owner=number
    )


def engine_pair(root: Path, cli: Callable[..., bytes]) -> None:
    """Propose a second way to lose queue priority and check it on both builds."""
    shrink = dict(op="reduce", symbol="X", order_id=1, quantity=2)
    rows = [order(1, "BUY", 5), order(2, "BUY", 5), shrink]
    (root / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    builds = [shlex.join([sys.executable, str(ADAPTER), name]) for name in ("reduce", "corrected")]
    selection = ["--trace", "trace.jsonl", "--include-rows"]
    selection += ["--original-cmd", builds[0], "--corrected-cmd", builds[1]]
    case = json.loads(cli("export", *selection))
    config = json.loads(cli("connect", *selection))["mcpServers"]["tracebook"]
    reply = dict(
        artifact_type="tracebook.agent_reply",
        schema_version=2,
        case_id=case["case_id"],
        task="regression",
        findings=case["captures"],
        proposal={
            "events": [order(1, "SELL", 9), order(2, "SELL", 5), order(3, "SELL", 4), shrink]
        },
    )
    asyncio.run(asyncio.wait_for(exchange(config, case, reply), 60))
    (root / "pair.json").write_text(json.dumps(reply))
    verify = ("verify", "pair.json", *selection, "--run-native")
    record = json.loads(cli(*verify, "--test-out", "regression.jsonl"))
    check(record["paired_run"]["verdict"] == "verified", "engine pair")
    reply["proposal"] = {"events": [order(1, "SELL", 9), shrink]}
    (root / "pair.json").write_text(json.dumps(reply))
    record = json.loads(cli(*verify, "--test-out", "unproven.jsonl", code=1))
    check(record["paired_run"]["verdict"] == "not_reproduced", "unproven verdict")
    check((root / "regression.jsonl").is_file(), "verified regression")
    check(not (root / "unproven.jsonl").exists(), "unproven regression")
    print("Engine pair verified over MCP. An unproven proposal was refused.")


def main() -> None:
    with tempfile.TemporaryDirectory() as location:
        root = Path(location)

        def cli(*args: str, code: int = 0) -> bytes:
            result = subprocess.run(  # nosec B603
                [*CLI, *args], cwd=root, capture_output=True, timeout=360
            )
            check(result.returncode == code, result.stderr.decode() or str(args))
            return result.stdout

        engine_pair(root, cli)
        cli("skill", "skills")
        check((root / "skills/tracebook/references/reply.md").is_file(), "skill references")
        case = json.loads(cli("export"))
        config = json.loads(cli("connect"))["mcpServers"]["tracebook"]
        reply = {
            "case_id": case["case_id"],
            "artifact_type": "tracebook.agent_reply",
            "schema_version": 1,
            "task": "regression",
            "findings": {},
            "proposal": {"offered": 7, "total": 8, "display": 1},
        }
        for key, report in case["captures"].items():
            reply["findings"][key] = {
                "source_sha256": report["source_sha256"],
                "observations": 5,
                "inconsistent_observations": 3 if key == "affected" else 0,
                "first_line": 2 if key == "affected" else None,
                "violations": report["violations"],
            }
        asyncio.run(asyncio.wait_for(exchange(config, case, reply), 60))
        path = root / "reply.json"
        path.write_text(json.dumps({**reply, "case_id": "stale"}))
        cli("verify", path.name, "--run-native", "--output", "invalid.json", code=2)
        check(not (root / "invalid.json").exists(), "stale receipt")
        path.write_text(json.dumps(reply))
        record = json.loads(
            cli("verify", path.name, "--run-native", "--test-out", "status_test.go")
        )
        check(record["scope"] == "native_regression" and len(record["native_runs"]) == 2, "runs")
        for pair in record["native_runs"]:
            check(pair["affected"]["subtests"]["agent_refill"] == "fail", "original")
            check(list(pair["control"]["subtests"].values()) == ["pass"] * 6, "control")
        print("MCP exchange, stale refusal and 24 native subtest outcomes verified.")


if __name__ == "__main__":
    main()
