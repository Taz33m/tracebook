"""A proposal counts only when two real builds disagree for the reason the case shows."""

import json
import shlex
import sys
from pathlib import Path

import pytest

from tracebook.agent import pair
from tracebook.agent.case import encode, validate
from tracebook.conformance.cli import short_main
from tracebook.events import MarketEvent, load_market_events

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
        "schema_version": 2,
        "case_id": case["case_id"],
        "task": "regression",
        "findings": case["captures"],
        "proposal": {"events": rows},
    }


REDUCE = [order(1), order(2), change("reduce", 1, 2), order(3, "SELL", 3)]
REPLACE = [order(1), order(2), change("replace", 1, 3), order(3, "SELL", 3)]


def essential(count, compared):
    return dict(
        event_count=count,
        one_minimal=True,
        supplied_one_minimal=True,
        compared_with_supplied=compared,
    )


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
    assert record["scope"] == "paired_regression" and record["schema_version"] == 2
    paired = record["paired_run"]
    assert paired["verdict"] == "verified" and paired["runs_per_build"] == 2
    # The order ahead of the change and the later trade are not needed to show the defect.
    assert paired["essential"] == essential(3, "different_pattern")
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
    assert paired["observed_symptom"] == seen
    assert not out.exists()


def fill(buyer, seller, quantity, price="100", symbol="X"):
    return dict(
        symbol=symbol, buy_order_id=buyer, sell_order_id=seller, price=price, quantity=str(quantity)
    )


def outcome(trades=(), **books):
    return dict(
        status="applied",
        reason=None,
        trades=list(trades),
        books=[dict(symbol=k, bids=bids, asks=[]) for k, bids in books.items()],
    )


def resting(number, quantity="5", price="100", owner=1):
    return dict(
        order_id=number,
        price=price,
        remaining_quantity=quantity,
        owner=owner,
        order_type="LIMIT",
    )


ALLOCATED = "same quantity, allocated differently"
SUBMITTED = tuple(
    MarketEvent("new", symbol, number, side="BUY", price=1, quantity=1)
    for symbol in "XY"
    for number in (1, 2, 9)
)


@pytest.mark.parametrize(
    "expected,observed,name",
    [
        # The maker is wrong in each of these, but a different field is compared first.
        ([fill(9, 1, 5)], [fill(9, 2, 5)], ALLOCATED),
        ([fill(9, 1, 5)], [fill(9, 2, 3), fill(9, 1, 2)], ALLOCATED),
        ([fill(1, 9, 5)], [fill(2, 9, 5)], ALLOCATED),
        ([fill(9, 1, 2), fill(9, 2, 2)], [fill(9, 2, 2), fill(9, 1, 2)], ALLOCATED),
        ([fill(9, 1, 5)], [fill(9, 1, 4)], "too little traded"),
        ([], [fill(9, 1, 4)], "too much traded"),
        ([fill(9, 1, 5)], [fill(9, 1, 5, "99")], "different prices"),
        ([fill(9, 1, 5)], [fill(9, 1, 4, "99")], "too little traded, different prices"),
        ([fill(9, 1, 5)], [fill(9, 1, 5, symbol="Y")], "traded in another symbol"),
        ([fill(9, 1, 5)], [fill(9, 7, 5)], ALLOCATED + ", fills name an unknown order"),
        # These totals are equal at the default decimal precision.
        ([fill(9, 1, 10**17)], [fill(9, 1, f"{10**17}.000000000001")], "too much traded"),
    ],
)
def test_trade_symptoms_describe_the_outcome_not_the_first_field(expected, observed, name):
    assert pair.symptom(outcome(expected), outcome(observed), SUBMITTED) == name


@pytest.mark.parametrize(
    "expected,observed,name",
    [
        ([resting(1), resting(2)], [resting(2), resting(1)], "different queue order"),
        ([resting(1)], [], "orders missing from the book"),
        ([], [resting(1)], "extra orders resting"),
        ([resting(1)], [resting(1, "4")], "different remaining quantity"),
        ([resting(1)], [resting(1, price="99")], "orders resting at another price"),
        ([resting(1)], [resting(1, owner=2)], "different order details"),
        (
            [resting(1)],
            [resting(555)],
            "orders missing from the book, extra orders resting, book names an unknown order",
        ),
    ],
)
def test_book_symptoms_separate_queue_order_from_other_changes(expected, observed, name):
    assert pair.symptom(outcome(X=expected), outcome(X=observed), SUBMITTED) == name


@pytest.mark.parametrize(
    "defects,supplied,proposal,seen",
    [
        (
            "price+symbol",
            [order(1, "SELL"), order(2)],
            [dict(order(1, "SELL", 4), symbol="Y"), dict(order(2), symbol="Y")],
            "traded in another symbol, fills name an unknown order",
        ),
        (
            "reduce+rename",
            REDUCE[:3],
            [dict(order(1), symbol="Y")],
            "orders missing from the book, extra orders resting, book names an unknown order",
        ),
    ],
)
def test_second_defect_behind_the_same_field_is_not_verified(
    tmp_path, capsys, defects, supplied, proposal, seen
):
    flags = select(tmp_path, supplied, defects)
    case = export(capsys, flags)
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case, proposal)))
    assert run("verify", reply, *flags, "--run-native") == 1
    paired = json.loads(capsys.readouterr().out)["paired_run"]
    assert paired["verdict"] == "different_symptom" and paired["observed_symptom"] == seen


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
    assert result["scope"] == "recorded_observations" and result["paired_run"] is None
    out = tmp_path / "unproven.jsonl"
    assert run("verify", reply, *flags, "--test-out", out) == 2
    assert not out.exists()


CLEAR = dict(op="clear", symbol="X")


def with_change(**extra):
    """Add a field that the operation ignores."""
    return [*REDUCE[:2], {**REDUCE[2], **extra}, REDUCE[3]]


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
        (lambda r: r["proposal"].update(events=with_change(price=7)), "repeats"),
        (lambda r: r["proposal"].update(events=with_change(owner=7)), "repeats"),
        (lambda r: r["proposal"].update(events=[dict(order(1), owner=-1), *REDUCE[1:]]), "repeats"),
        (lambda r: r["proposal"]["events"][0].update(symbol="X" * 4096), "longer than"),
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
    assert original[1:] == [str(ADAPTER.relative_to(ROOT)), "reduce"]
    assert server[server.index("--workdir") + 1] == str(ROOT)
    assert server[server.index("--timeout") + 1] == "9.0"
    monkeypatch.chdir(tmp_path)
    served = []
    monkeypatch.setattr("tracebook.agent.server.serve", served.append)
    assert run(*server[server.index("serve") :]) == 0
    assert served[0]["case_id"] == case["case_id"]


@pytest.mark.parametrize(
    "padding",
    [
        [CLEAR],
        # These two only trade with each other, so neither can be removed alone.
        [order(1, "SELL"), order(2)],
        [dict(order(9), symbol="W"), dict(order(1), symbol="Y")],
        [order(9, price=90)],
        [order(8, "SELL", price=120), dict(op="cancel", symbol="X", order_id=8)],
    ],
)
def test_padding_the_supplied_failure_is_not_a_new_regression(tmp_path, capsys, padding):
    flags = select(tmp_path, [dict(order(1), symbol="Y"), *REDUCE], "reduce")
    case = export(capsys, flags)
    # Each symbol has its own IDs, so renaming an order in another book changes nothing.
    with pytest.raises(ValueError, match="repeats"):
        pair.validate(case, answer(case, [dict(order(9), symbol="Y"), *REDUCE]))
    reply, out = tmp_path / "reply", tmp_path / "new.jsonl"
    reply.write_bytes(encode(answer(case, [*padding, *REDUCE])))
    assert run("verify", reply, *flags, "--run-native", "--test-out", out) == 1
    paired = json.loads(capsys.readouterr().out)["paired_run"]
    assert paired["verdict"] == "repeats_supplied_failure"
    assert not out.exists()


def test_receipt_says_when_only_prices_or_sizes_changed(tmp_path, capsys, reduce_case):
    flags, case = reduce_case
    resized = [order(1, quantity=8, price=70), order(2, price=70), change("reduce", 1, 1)]
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case, resized)))
    assert run("verify", reply, *flags, "--run-native") == 0
    printed = capsys.readouterr()
    assert pair.NOTES["resized"] in printed.err
    assert json.loads(printed.out)["paired_run"]["essential"] == essential(3, "resized")


def engines(flags):
    return pair.EnginePair.parse(
        flags[1], flags[3], flags[5], pair.ConformanceConfig(), 5.0, Path.cwd()
    )


@pytest.mark.parametrize("changed", ["corrected", "price", "reduce+price"])
def test_build_that_changes_after_the_case_is_an_error(tmp_path, changed):
    mode = tmp_path / "mode"
    adapter = tmp_path / "adapter.py"
    source = ADAPTER.read_text(encoding="utf-8")
    assert source.count("Build(config, sys.argv[1])") == 1
    adapter.write_text(
        source.replace("Build(config, sys.argv[1])", f"Build(config, open({str(mode)!r}).read())"),
        encoding="utf-8",
    )
    mode.write_text("reduce", encoding="utf-8")
    flags = select(tmp_path, REDUCE, "reduce")
    flags[3] = command("unused", adapter)
    selected = engines(flags)
    case = pair.build(selected)
    reply = pair.validate(case, answer(case, REPLACE))
    mode.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="changed since the case was built"):
        pair.run(selected, case, reply)


@pytest.mark.parametrize("data", [b"", b"[" * 24000, b'{"op":"new"}\n', b"[]"])
def test_malformed_traces_are_input_errors(tmp_path, capsys, data):
    flags = select(tmp_path, REDUCE, "reduce")
    for suffix in (".jsonl", ".json"):
        flags[1] = tmp_path / ("bad" + suffix)
        flags[1].write_bytes(data)
        assert run("export", *flags) == 2
        assert "Traceback" not in capsys.readouterr().err


def test_outputs_never_overwrite_each_other_or_the_inputs(tmp_path, capsys, reduce_case):
    flags, case = reduce_case
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case, [order(1), change("reduce", 1, 2)])))
    (tmp_path / "link").symlink_to(tmp_path)
    shared = tmp_path / "saved.jsonl"
    for first, second in ((shared, shared), (shared, tmp_path / "link/saved.jsonl")):
        args = ["--run-native", "--test-out", first, "--output", second]
        assert run("verify", reply, *flags, *args) == 2
        assert "different files" in capsys.readouterr().err and not shared.exists()
    shared.write_text("keep", encoding="utf-8")
    assert run("verify", reply, *flags, "--run-native", "--output", shared) == 2
    assert shared.read_text(encoding="utf-8") == "keep"


def test_plain_arguments_are_not_mistaken_for_files(tmp_path, capsys, monkeypatch):
    (tmp_path / "reduce").write_text("unrelated", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    flags = select(tmp_path, REDUCE, "reduce")
    case = export(capsys, flags)
    assert case["origin"]["original"]["version"] == "reduce"
    programs = pair._programs(engines(flags).original, tmp_path)
    assert [row["name"] for row in programs] == [Path(sys.executable).name, ADAPTER.name]


def test_artifacts_have_a_closed_versioned_shape(tmp_path, capsys, reduce_case):
    flags, case = reduce_case
    assert set(case) == set(
        "artifact_type schema_version tracebook_version task include_rows matching trace origin "
        "captures at_failure symptom brief reply_shape case_id".split()
    )
    reply = tmp_path / "reply"
    reply.write_bytes(encode(answer(case, REPLACE)))
    assert run("verify", reply, *flags) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema_version"] == case["schema_version"] == 2
    assert set(receipt) == set(
        "artifact_type schema_version case_id task tracebook_version reply_sha256 origin findings "
        "scope proposal test_sha256 paired_run".split()
    )


def verdict_for(selected, case, rows):
    return pair.run(selected, case, pair.validate(case, answer(case, rows)))


def test_owner_on_one_side_of_the_book_is_a_label(tmp_path):
    flags = select(tmp_path, REDUCE, "reduce")
    config = pair.ConformanceConfig.from_dict({"self_trade_policy": "CANCEL_RESTING"})
    selected = pair.EnginePair.parse(flags[1], flags[3], flags[5], config, 5.0, Path.cwd())
    case = pair.build(selected)
    shared = [dict(order(1), owner=7), dict(order(2), owner=7), REDUCE[2]]
    with pytest.raises(ValueError, match="repeats"):
        pair.validate(case, answer(case, shared))
    assert verdict_for(selected, case, [CLEAR, *shared])[0] == "repeats_supplied_failure"


def test_order_type_that_changes_nothing_is_not_new(tmp_path):
    rows = [order(1, "SELL"), order(2)]
    selected = engines(select(tmp_path, rows, "price"))
    case = pair.build(selected)
    for kind in ("IOC", "FOK"):
        filled = [rows[0], dict(rows[1], order_type=kind)]
        assert verdict_for(selected, case, filled)[0] == "repeats_supplied_failure"


def test_unfinished_checks_are_undecided(tmp_path, monkeypatch):
    selected = engines(select(tmp_path, REDUCE, "reduce"))
    case = pair.build(selected)
    rows = [order(4, "SELL", 2), order(5, "SELL", 9), order(6, "SELL", 4), change("reduce", 5, 4)]
    assert verdict_for(selected, case, rows)[0] == "verified"
    monkeypatch.setattr(pair, "REDUCTION_TRIALS", 1)
    verdict, record = verdict_for(selected, case, rows)
    assert verdict == "undecided" and record["essential"]["one_minimal"] is False
    monkeypatch.setattr(pair, "REDUCTION_TRIALS", 256)
    monkeypatch.setattr(pair, "SEARCH_STEPS", 0)
    assert verdict_for(selected, case, rows)[0] == "undecided"


def patched(tmp_path, old, new):
    adapter = tmp_path / "adapter.py"
    source = ADAPTER.read_text(encoding="utf-8")
    assert source.count(old) == 1
    adapter.write_text(source.replace(old, new), encoding="utf-8")
    return adapter


def test_other_side_is_not_called_another_price():
    flipped = dict(outcome(), books=[dict(symbol="X", bids=[], asks=[resting(1)])])
    expected = outcome(X=[resting(1)])
    assert pair.symptom(expected, flipped, SUBMITTED) == "orders resting on the other side"


def test_changed_matching_rules_are_an_error(tmp_path):
    flags = select(tmp_path, REDUCE, "reduce")
    selected = engines(flags)
    case = pair.build(selected)
    reply = pair.validate(case, answer(case, REPLACE))
    config = pair.ConformanceConfig.from_dict({"self_trade_policy": "CANCEL_RESTING"})
    other = pair.EnginePair.parse(flags[1], flags[3], flags[5], config, 5.0, Path.cwd())
    with pytest.raises(ValueError, match="matching rules changed"):
        pair.run(other, case, reply)


def test_build_that_recovers_during_reduction_is_an_error(tmp_path):
    log = tmp_path / "launches"
    log.write_text("", encoding="utf-8")
    counting = f"""log = open({str(log)!r}, "a+")
        log.write("x")
        log.seek(0)
        if len(log.read()) > 6:
            defects = "corrected"
        self.defects"""
    flags = select(tmp_path, REDUCE, "reduce")
    flags[3] = command("reduce", patched(tmp_path, "self.defects =", counting + " ="))
    selected = engines(flags)
    case = pair.build(selected)
    with pytest.raises(ValueError, match="changed its behavior"):
        verdict_for(selected, case, [CLEAR, *REDUCE[:3]])


def test_crash_on_a_shortened_sequence_does_not_reject_a_good_proposal(tmp_path):
    strict = """if event.op == "reduce" and self._resting(event) is None:
            raise SystemExit(3)
        order ="""
    flags = select(tmp_path, REDUCE, "reduce")
    flags[3] = command(
        "reduce", patched(tmp_path, "order = self._resting", strict + " self._resting")
    )
    selected = engines(flags)
    case = pair.build(selected)
    rows = [order(5, "SELL", 9), order(6, "SELL", 4), change("reduce", 5, 4)]
    assert verdict_for(selected, case, rows)[0] == "verified"


def test_later_orders_cannot_make_an_unknown_id_look_known(tmp_path):
    rows = [dict(order(1), symbol="Y"), dict(op="cancel", symbol="Y", order_id=555)]
    case = pair.build(engines(select(tmp_path, rows, "rename")))
    assert "book names an unknown order" in case["symptom"]


def test_shared_owner_under_a_policy_that_ignores_it_is_not_new(tmp_path):
    rows = [order(1, "SELL"), order(2)]
    selected = engines(select(tmp_path, rows, "price"))
    shared = [dict(row, owner=7) for row in rows]
    assert verdict_for(selected, pair.build(selected), shared)[0] == "repeats_supplied_failure"


def test_reusing_a_finished_order_id_is_not_new(tmp_path):
    rows = [order(1, "SELL", 5), order(2, quantity=2), order(3, quantity=2)]
    selected = engines(select(tmp_path, rows, "stale"))
    case = pair.build(selected)
    reused = [*rows[:2], dict(rows[2], order_id=2)]
    assert verdict_for(selected, case, reused)[0] == "repeats_supplied_failure"
    mirrored = [order(1, quantity=5), order(2, "SELL", 2), order(3, "SELL", 2)]
    assert verdict_for(selected, case, mirrored)[0] == "verified"


def test_failure_that_needs_many_orders_can_still_be_verified(tmp_path):
    def sweep(size):
        return [*(order(n, "SELL", size) for n in range(1, 18)), order(18, quantity=17 * size)]

    selected = engines(select(tmp_path, sweep(1), "sweep"))
    verdict, record = verdict_for(selected, pair.build(selected), sweep(2))
    assert verdict == "verified"
    assert record["essential"] == dict(essential(18, "resized"))
