"""Read-only, versioned transport audit of one retained V1 qualification receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any

AUDIT = "qualification-receipt-audit-v1"
PROTOCOL = "agent-qualification-v1"
# The frozen V1 runner's other terminal state, "unreadable", means the transcript could not
# be read. That is missing evidence, so it is deliberately absent here.
NOT_COMPLETED_STATES = frozenset({"completed-with-error-events", "failed", "incomplete"})


class ReceiptError(ValueError):
    """A receipt cannot support an audit finding."""


def _platform_supported() -> bool:
    return os.open in os.supports_dir_fd and all(
        hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")
    )


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ReceiptError("duplicate JSON key")
        result[key] = value
    return result


def _read(directory: int, name: str) -> tuple[dict, str]:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ReceiptError("expected a regular file")
        data = stream.read()
    value = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ReceiptError("expected a JSON object")
    return value, hashlib.sha256(data).hexdigest()


def inspect(directory: int, generation: str) -> dict:
    metadata, digest = _read(directory, "metadata.json")
    condition = metadata.get("condition")
    if metadata.get("protocol") != PROTOCOL or metadata.get("agent") not in ("codex", "claude"):
        raise ReceiptError("unsupported receipt")
    if generation == "baseline":
        if condition != "baseline" or "treatment_freeze_sha256" in metadata:
            raise ReceiptError("expected baseline receipt")
    elif generation == "treatment":
        freeze = metadata.get("treatment_freeze_sha256")
        if (
            condition not in ("docs", "skill")
            or not isinstance(freeze, str)
            or re.fullmatch(r"[0-9a-f]{64}", freeze) is None
        ):
            raise ReceiptError("expected treatment receipt")
    else:
        raise ReceiptError("unsupported generation")

    code = metadata.get("exit_code")
    timeout = metadata.get("timed_out")
    deadline = metadata.get("timeout_seconds")
    if type(code) is not int or type(timeout) is not bool:
        transport = "missing_or_invalid"
    else:
        transport = "successful_exit" if code == 0 and not timeout else "unsuccessful_exit"
    budget = "missing_or_invalid"
    if type(deadline) is int and deadline > 0:
        budget = "matches" if deadline == 7200 else "differs"

    result = {"transport": transport, "v1_timeout_budget": budget}
    if generation == "baseline":
        if metadata["agent"] == "claude":
            source = metadata.get("model_identifier_source")
            result["model_receipt"] = (
                "reported_from_transcript"
                if source == "transcript"
                and isinstance(metadata.get("model_identifier"), str)
                and metadata["model_identifier"].strip()
                else "missing_observed_identity"
            )
        return result

    result["technical_verdict"] = "missing_or_invalid"
    try:
        verdict, _ = _read(directory, "pre-score-verdict.json")
    except (OSError, ValueError, RecursionError):
        return result
    if (
        verdict.get("kind") != "agent-qualification-pre-score-run-verdict-v1"
        or verdict.get("protocol") != PROTOCOL
        or not isinstance(metadata.get("run_id"), str)
        or not metadata["run_id"]
        or verdict.get("run_id") != metadata["run_id"]
        or verdict.get("metadata_sha256") != digest
        or type(verdict.get("valid")) is not bool
    ):
        return result
    for field in ("exit_code", "timed_out", "terminal_state"):
        if (
            field not in verdict
            or type(verdict[field]) is not type(metadata.get(field))
            or verdict[field] != metadata.get(field)
        ):
            return result
    result["technical_verdict"] = "accepted" if verdict["valid"] else "rejected"
    state = metadata.get("terminal_state")
    if state == "completed":
        result["terminal_event"] = "completed"
    elif isinstance(state, str) and state in NOT_COMPLETED_STATES:
        result["terminal_event"] = "not_completed"
    else:
        result["terminal_event"] = "missing_or_invalid"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", choices=["baseline", "treatment"])
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args(argv)
    output = {"audit": AUDIT, "generation": args.generation}
    if not _platform_supported():
        print(json.dumps({**output, "receipt": "unsupported_platform"}))
        return 2
    try:
        directory = os.open(args.run_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            findings = inspect(directory, args.generation)
        finally:
            os.close(directory)
    except (OSError, ValueError, RecursionError):
        print(json.dumps({**output, "receipt": "missing_invalid_or_unbound"}))
        return 2
    values = set(findings.values())
    if "missing_or_invalid" in values or "missing_observed_identity" in values:
        status = 2
    elif values.intersection({"unsuccessful_exit", "differs", "not_completed", "rejected"}):
        status = 1
    else:
        status = 0
    print(json.dumps({**output, **findings}, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
