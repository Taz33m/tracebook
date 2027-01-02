"""A proposal counts only when two real builds disagree for the reason the case shows."""

import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tracebook.agent import pair
from tracebook.agent.case import encode, validate
from tracebook.conformance import Observation, Outcome
from tracebook.conformance.cli import short_main
from tracebook.conformance.model import TradeFill
from tracebook.events import load_market_events

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "tests/fixtures/priority_adapter.py"


def order(number, side="BUY", quantity=5, price=100, **extra):
    return dict(
        op="new",
        symbol="X",
        order_id=number,
        side=side,
        quantity=quantity,
        price=price,
        owner=number,
        **extra,
    )


def change(op, number, quantity):
    return dict(op=op, symbol="X", order_id=number, quantity=quantity)


def command(build, adapter=ADAPTER):
    return shlex.join([sys.executable, str(adapter), build])


def select(tmp_path, rows, original, corrected="corrected"):
    trace = tmp_path / "private trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return [
        "--trace",
        trace,
        "--original-cmd",
        command(original),
        "--corrected-cmd",
        command(corrected),
        "--include-rows",
    ]


def run(*args):
    return short_main(["agent", *map(str, args)])


def export(capsys, flags):
    assert run("export", *flags) == 0
    return json.loads(capsys.readouterr().out)


def answer(case, rows):
    return {
        "artifact_type": "tracebook.agent_reply",
        "schema_version": 1,
        "case_id": case["case_id"],
        "task": "regression",
        "findings": case["captures"],
        "proposal": {"events": rows},
    }


REDUCE = [order(1), order(2), change("reduce", 1, 2), order(3, "SELL", 3)]
REPLACE = [order(1), order(2), change("replace", 1, 3), order(3, "SELL", 3)]


@pytest.fixture
def reduce_case(tmp_path, capsys):
    flags = select(tmp_path, REDUCE, "reduce")
    return flags, export(capsys, flags)


@pytest.mark.parametrize("defect,trace", [("reduce", REDUCE), ("replace", REPLACE)])
def test_new_route_to_the_same_defect_is_verified(tmp_path, capsys, defect, trace):
    flags = select(tmp_path, trace, defect)
    case = export(capsys, flags)
    # The queue is already wrong when the quantity changes, before anyone trades.
    assert case["captures"]["original"]["path"] == "$.state.books[0].bids[0].order_id"
    assert case["symptom"] == "different queue order"
    queues = [
        [o["order_id"] for o in case["at_failure"][side]["books"][0]["bids"]]
        for side in ("reference", "original")
    ]
    assert sorted(queues) == [[1, 2], [2, 1]] and queues[0] != queues[1]
    assert case["captures"]["corrected"]["event_index"] is None
    # Use the other side, a third order ahead of the change and a larger incoming order.
    rows = [
        order(4, "SELL", 2, 101),
        order(5, "SELL", 9, 101),
        order(6, "SELL", 4, 101),
        change(defect, 5, 4),
        order(7, "BUY", 5, 101),
    ]
    reply, out, receipt = (tmp_path / name for name in ("reply", "new.jsonl", "receipt"))
    reply.write_bytes(encode(answer(case, rows)))
    verify = ["verify", reply, *flags, "--run-native"]
    assert run(*verify, "--test-out", out, "--output", receipt) == 0
    assert "Verified" in capsys.readouterr().err
    record = json.loads(receipt.read_bytes())
    assert record["scope"] == "paired_regression" and record["native_runs"] == []
    paired = record["paired_run"]
    assert paired["verdict"] == "verified" and paired["runs_per_build"] == 2
    assert not paired["original"]["conformant"] and paired["corrected"]["conformant"]
    assert paired["original"]["engine"]["version"] == defect
    assert [p["name"] for p in paired["original"]["programs"]][1] == ADAPTER.name
    assert record["test_sha256"] == pair.digest(out.read_bytes())
    assert [event.order_id for event in load_market_events(out)] == [4, 5, 6, 5, 7]
    assert run(*verify, "--test-out", out) == 2  # Never replace an existing regression.


@pytest.mark.parametrize(
    "rows,verdict,seen",
    [
        # No queue forms, so the original has nothing to get wrong.
        ([order(1), change("reduce", 1, 2), order(3, "SELL", 3)], "not_reproduced", None),
        # This original also ignores cancellations, which is another defect.
        (
            [order(1), dict(op="cancel", symbol="X", order_id=1)],
            "different_symptom",
            "extra orders resting",
        ),
    ],
)
def test_unproven_proposals_leave_a_receipt_but_no_test(tmp_path, capsys, rows, verdict, seen):
    flags = select(tmp_path, REDUCE, "reduce+cancel")
    case = export(capsys, flags)
    reply, out, receipt = (tmp_path / name for name in ("reply", "new.jsonl", "receipt"))
    reply.write_bytes(encode(answer(case, rows)))
    args = ["verify", reply, *flags, "--run-native", "--test-out", out, "--output", receipt]
    assert run(*args) == 1
    assert "Not verified" in capsys.readouterr().err
    paired = json.loads(receipt.read_bytes())["paired_run"]
    assert paired["verdict"] == verdict
    assert paired["expected_symptom"] == "different queue order"
    assert paired["original"]["symptom"] == seen
    assert not out.exists()


def fill(buyer, seller, quantity, price="100"):
    return TradeFill("X", buyer, seller, price, str(quantity))


@pytest.mark.parametrize(
    "expected,observed,name",
    [
        # The maker is wrong in both, but a different field is compared first.
        ([fill(9, 1, 5)], [fill(9, 2, 5)], "same quantity, allocated differently"),
        ([fill(9, 1, 5)], [fill(9, 2, 3), fill(9, 1, 2)], "same quantity, allocated differently"),
        ([fill(1, 9, 5)], [fill(2, 9, 5)], "same quantity, allocated differently"),
        ([fill(9, 1, 5)], [fill(9, 1, 4)], "too little traded"),
        ([], [fill(9, 1, 4)], "too much traded"),
        ([fill(9, 1, 5)], [fill(9, 1, 5, "99")], "different prices"),
        (
            [fill(9, 1, 2), fill(9, 2, 2)],
            [fill(9, 2, 2), fill(9, 1, 2)],
            "same quantity, allocated differently",
        ),
    ],
)
def test_trade_symptoms_describe_the_outcome_not_the_first_field(expected, observed, name):
    steps = [
        Observation(1, Outcome("applied"), tuple(trades), "0" * 64, 0)
        for trades in (expected, observed)
    ]
    divergence = SimpleNamespace(category="trades", path="$.observation.trades[0].quantity")
    run = SimpleNamespace(
        report=SimpleNamespace(divergence=divergence),
        steps=[SimpleNamespace(reference=steps[0], candidate=steps[1])],
    )
    assert pair.symptom(run) == name


def test_failure_on_both_builds_is_not_a_regression(tmp_path, capsys):
    # The "corrected" build here fixes reductions and breaks replacements.
    flags = select(tmp_path, REDUCE, "reduce", "replace")
    case = export(capsys, flags)
    both = [*REDUCE[:2], change("replace", 1, 3), change("reduce", 2, 1), order(3, "SELL", 2)]
    for rows, verdict in ((REPLACE, "corrected_build_fails"), (both, "both_builds_fail")):
        reply = tmp_path / verdict
        reply.write_bytes(encode(answer(case, rows)))
        assert run("verify", reply, *flags, "--run-native") == 1
        assert json.loads(capsys.readouterr().out)["paired_run"]["verdict"] == verdict


def test_checking_a_reply_runs_no_proposal(tmp_path, capsys, monkeypatch, reduce_case):
    flags, case = reduce_case
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case, REPLACE)))
    monkeypatch.setattr(pair, "run", lambda *args: pytest.fail("ran an unrequested proposal"))
    assert run("verify", reply, *flags) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope"] == "recorded_observations" and "paired_run" not in result
    out = tmp_path / "unproven.jsonl"
    assert run("verify", reply, *flags, "--test-out", out) == 2
    assert not out.exists()


def relabelled(rows):
    names = {1: 71, 2: 72, 3: 73}
    return [
        {**row, "symbol": "Y", "order_id": names[row["order_id"]], "timestamp_ns": 9}
        | ({"owner": names[row["owner"]]} if "owner" in row else {})
        for row in rows
    ]


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (lambda r: r.update(case_id="old"), "stale"),
        (lambda r: r.update(verdict="verified"), "disagree"),
        (lambda r: r.update(schema_version=True), "disagree"),
        (lambda r: r["findings"]["original"].update(event_index=4), "disagree"),
        (lambda r: r["findings"]["corrected"].update(observed=1), "disagree"),
        (lambda r: r["findings"].pop("corrected"), "disagree"),
        (lambda r: r.pop("proposal"), "only events"),
        (lambda r: r["proposal"].update(command="sh"), "only events"),
        (lambda r: r["proposal"].update(events=[]), "1 to 64"),
        (lambda r: r["proposal"].update(events=[order(1)] * 65), "1 to 64"),
        (lambda r: r["proposal"].update(events=["sh"]), "event 1"),
        (lambda r: r["proposal"]["events"][0].update(code="sh"), "event 1"),
        (lambda r: r["proposal"]["events"][0].update(price=True), "price"),
        (lambda r: r["proposal"]["events"][0].update(price=float("nan")), "finite"),
        (lambda r: r["proposal"]["events"][0].update(price={"a": 1}), "price"),
        (lambda r: r["proposal"].update(events=REDUCE), "repeats"),
        (lambda r: r["proposal"].update(events=relabelled(REDUCE)), "repeats"),
        (lambda r: r["proposal"].update(events=[*REDUCE, order(9, price=90)]), "repeats"),
    ],
)
def test_untrusted_replies_are_refused_before_any_engine_runs(reduce_case, mutation, reason):
    _, case = reduce_case
    reply = json.loads(encode(answer(case, REPLACE)))
    mutation(reply)
    with pytest.raises(ValueError, match=reason):
        validate(case, json.dumps(reply).encode())


@pytest.mark.parametrize(
    "original,corrected,observed",
    [
        ("corrected", "corrected", "not reproduced"),
        ("reduce", "reduce", "both builds fail"),
        ("corrected", "reduce", "corrected build fails"),
    ],
)
def test_case_requires_a_failure_only_on_the_original(
    tmp_path, capsys, original, corrected, observed
):
    assert run("export", *select(tmp_path, REDUCE, original, corrected)) == 2
    assert observed in capsys.readouterr().err


def test_broken_adapter_is_an_error_and_never_a_reproduction(tmp_path, capsys):
    broken = tmp_path / "broken.py"
    broken.write_text("raise SystemExit(3)\n", encoding="utf-8")
    flags = select(tmp_path, REDUCE, "reduce")
    flags[3] = command("reduce", broken)
    assert run("export", *flags) == 2
    flags[3] = "tracebook-no-such-adapter"
    assert run("export", *flags) == 2
    assert "not found" in capsys.readouterr().err


def test_changed_build_or_trace_is_stale(tmp_path, capsys):
    adapter = tmp_path / "adapter.py"
    adapter.write_bytes(ADAPTER.read_bytes())
    flags = select(tmp_path, REDUCE, "reduce")
    flags[3] = command("reduce", adapter)
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(export(capsys, flags), REPLACE)))
    assert run("verify", reply, *flags) == 0
    adapter.write_text(
        adapter.read_text(encoding="utf-8").replace("engine_version=defect", 'engine_version="2"'),
        encoding="utf-8",
    )
    assert run("verify", reply, *flags, "--run-native") == 2
    flags[3] = command("reduce")
    assert run("verify", reply, *flags) == 0
    assert run("verify", reply, *flags, "--tick-size", 1) == 2


def test_selection_is_explicit_about_scope_and_disclosure(tmp_path, capsys):
    flags = select(tmp_path, REDUCE, "reduce")
    for bad in (
        flags[:-1],  # Sharing the orders needs consent.
        flags[2:],
        flags[:4] + flags[6:],
        [*flags, "--input", tmp_path],
        [*flags, "--task", "explain"],
        ["--tick-size", 1],
        ["--timeout", 1],
    ):
        assert run("export", *bad) == 2, bad
    capsys.readouterr()
    assert run("connect", *flags, "--format", "html") == 2
    long = select(tmp_path, [order(i) for i in range(1, 66)], "reduce")
    capsys.readouterr()
    assert run("export", *long) == 2
    assert "minimize --control-cmd" in capsys.readouterr().err


def test_connection_settings_work_from_another_directory(tmp_path, capsys, monkeypatch):
    flags = select(tmp_path, REDUCE, "reduce")
    monkeypatch.chdir(ROOT)
    flags[1] = Path(flags[1])
    flags[3] = command("reduce", ADAPTER.relative_to(ROOT))
    case = export(capsys, flags)
    assert "private trace" not in json.dumps(case) and str(ROOT) not in json.dumps(case)
    assert run("connect", *flags, "--tick-size", "0.01", "--timeout", 9) == 0
    server = json.loads(capsys.readouterr().out)["mcpServers"]["tracebook"]["args"]
    assert server[server.index("--expect") + 1] == case["case_id"]
    original = shlex.split(server[server.index("--original-cmd") + 1])
    assert original[1:] == [str(ADAPTER), "reduce"]
    assert server[server.index("--timeout") + 1] == "9.0"
    monkeypatch.chdir(tmp_path)
    served = []
    monkeypatch.setattr("tracebook.agent.server.serve", served.append)
    assert run(*server[server.index("serve") :]) == 0
    assert served[0]["case_id"] == case["case_id"]
