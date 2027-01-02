"""Check proposals against real before and after revisions, including ones that must fail.

Usage: python agent_proposals.py ENGINES, where ENGINES is the output of build.sh.
"""

from __future__ import annotations

import json
import shlex
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLI = [sys.executable, "-m", "tracebook.conformance.cli", "agent"]


def new(number, side, quantity, price, owner, order_type="LIMIT") -> dict:
    return dict(
        op="new",
        symbol="Z",
        order_id=number,
        side=side,
        quantity=quantity,
        price=price,
        owner=owner,
        order_type=order_type,
    )


# An own order rests alone. The Go build before ce1d453c ignores it under pro-rata.
OWN_ORDER = [new(1, "SELL", 9, 100, 1), new(2, "BUY", 3, 100, 1)]

PAIRS = {
    "Rust 25a2ce7f, fill-or-kill eligibility": dict(
        builds=(
            "111def110fde5eee5c756463f7546e3e22fb4f8f",
            "25a2ce7fbcd44bebeae6a503b23221b018422438",
        ),
        options=["--self-trade-policy", "CANCEL_RESTING"],
        trace=(HERE / "reduced.jsonl").read_text(encoding="utf-8"),
        proposals={
            "verified": [
                new(1, "BUY", 4, 50, 7),
                new(2, "BUY", 4, 50, 7),
                new(3, "SELL", 6, 50, 7, "FOK"),
            ],
            "not_reproduced": [new(1, "BUY", 4, 50, 7), new(3, "SELL", 6, 50, 8, "FOK")],
        },
    ),
    "Go ce1d453c, pro-rata own orders": dict(
        builds=(
            "c354ff37fa3f085656ed9bfae6f6d7a5d0c53977",
            "ce1d453c6fdfdaf8a730bb2905d7495b89cb5067",
        ),
        options=["--algorithm", "pro_rata", "--self-trade-policy", "CANCEL_RESTING"],
        trace="".join(json.dumps(row) + "\n" for row in OWN_ORDER),
        proposals={
            "verified": [
                new(1, "BUY", 6, 70, 4),
                new(2, "BUY", 3, 70, 4),
                new(3, "SELL", 4, 70, 4),
            ],
            # Another account shares the level. The corrected build differs here as well.
            "both_builds_fail": [
                new(1, "BUY", 6, 70, 3),
                new(2, "BUY", 6, 70, 4),
                new(3, "SELL", 6, 70, 4),
            ],
            "not_reproduced": [
                new(1, "BUY", 6, 70, 3),
                new(2, "BUY", 6, 70, 4),
                new(3, "SELL", 6, 70, 5),
            ],
        },
    ),
}


def agent(root: Path, *args: str) -> tuple[int, dict]:
    done = subprocess.run(  # nosec B603
        [*CLI, *args], cwd=root, capture_output=True, text=True, timeout=120
    )
    if done.returncode not in (0, 1):
        raise ValueError(done.stderr.strip())
    return done.returncode, json.loads(done.stdout)


def main(engines: Path) -> None:
    for name, pair in PAIRS.items():
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "trace.jsonl").write_text(pair["trace"], encoding="utf-8")
            before, after = (shlex.quote(str(engines / build)) for build in pair["builds"])
            selection = ["--trace", "trace.jsonl", "--include-rows", *pair["options"]]
            selection += ["--original-cmd", before, "--corrected-cmd", after]
            _, case = agent(root, "export", *selection)
            for side, build in zip(("original", "corrected"), pair["builds"]):
                if case["origin"][side]["version"] != build:
                    raise ValueError(f"{name}: unexpected {side} revision")
            for verdict, events in pair["proposals"].items():
                reply = dict(
                    artifact_type="tracebook.agent_reply",
                    schema_version=2,
                    case_id=case["case_id"],
                    task="regression",
                    findings=case["captures"],
                    proposal=dict(events=events),
                )
                (root / "reply.json").write_text(json.dumps(reply), encoding="utf-8")
                code, receipt = agent(root, "verify", "reply.json", *selection, "--run-native")
                observed = receipt["paired_run"]["verdict"]
                if observed != verdict or code != (0 if verdict == "verified" else 1):
                    raise ValueError(f"{name}: expected {verdict}, observed {observed}")
                essential = receipt["paired_run"]["essential"] or {}
                print(f"{name}: {verdict}", essential.get("compared_with_supplied") or "")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
