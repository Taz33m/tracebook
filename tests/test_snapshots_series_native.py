"""Replay exports captured straight from the pinned pro-rata engine."""

import json
import os
from pathlib import Path
import subprocess  # nosec B404

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/snapshots/series"
MAPPING = ROOT / "examples/snapshots/go/checkpoint-map.json"


def test_coarse_checkpoints_hide_one_transient_allocation():
    fine = (EXAMPLES / "fine.jsonl").read_bytes().splitlines()
    coarse = (EXAMPLES / "coarse.jsonl").read_bytes().splitlines()
    assert coarse == fine[1::2]
    assert [json.loads(line)["index"] for line in fine] == [1, 2, 3, 4]
    orders = json.loads(fine[2])["book"]["Orders"]
    assert [(row["client_order_id"], row["remaining_qty"]) for row in orders] == [
        ("11", 666666),
        ("12", 1333334),
    ]
    assert json.loads(fine[3])["book"]["Orders"] is None


@pytest.fixture(scope="module")
def pinned_engine(tmp_path_factory):
    if os.environ.get("TRACEBOOK_TEST_GO_NATIVE") != "1":
        pytest.skip("requires cached Go dependencies")
    tmp_path = tmp_path_factory.mktemp("native")
    env = {**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOPROXY": "off"}
    binary = tmp_path / "capture"
    subprocess.run(  # nosec B603 B607
        ["go", "build", "-mod=readonly", "-o", binary, "../snapshot_exports/series/main.go"],
        cwd=ROOT / "integrations/intrepid_orderbook",
        env=env,
        check=True,
        timeout=120,
    )
    return binary


def test_rebuild_checkpoint_series_with_pinned_engine(pinned_engine):
    for mode in ("fine", "coarse"):
        actual = subprocess.check_output([pinned_engine, mode], timeout=10)  # nosec B603
        assert actual == (EXAMPLES / f"{mode}.jsonl").read_bytes()


def _reference(tmp_path, capsys, every, events=EXAMPLES / "pro-rata.jsonl", *, digests=False):
    from tracebook.conformance.cli import main

    args = [
        "snapshot",
        str(events),
        "--algorithm",
        "pro_rata",
        "--emit",
        "frames",
        "--every",
        str(every),
    ]
    if digests:
        args.append("--input-digests")
    assert main(args) == 0
    path = tmp_path / "reference.jsonl"
    path.write_text(capsys.readouterr().out)
    return path


def _args(reference, mode, directory=EXAMPLES):
    return [
        "diff",
        "--frames",
        str(reference),
        str(directory / f"{mode}.jsonl"),
        "--actual-map",
        str(MAPPING),
    ]


def test_fine_export_finds_different_remainders_before_a_matching_empty_book(tmp_path, capsys):
    from tracebook.conformance.cli import main

    args = _args(_reference(tmp_path, capsys, 1), "fine")
    assert main([*args, "--json"]) == 1
    result = capsys.readouterr().out
    assert str(tmp_path) not in result and str(MAPPING) not in result
    report = json.loads(result)
    assert report["projections"]["actual"] == json.loads(MAPPING.read_text())
    assert report["checked_checkpoints"] == dict(depth=4, orders=3, priority=2, owners=3)
    assert not report["matches"] and report["last_matches"]
    assert (report["last_index"], report["different_checkpoints"]) == (4, 1)
    first = report["first_difference"]
    assert (first["previous_match"], first["index"], first["next_match"]) == (2, 3, 4)
    (change,) = first["report"]["differences"]
    assert change["expected"] == change["actual"] == dict(quantity="2", orders=2)
    assert change["queue"]["resized"] == [
        dict(order_id="11", expected="0.666666666667", actual="0.666666"),
        dict(order_id="12", expected="1.333333333333", actual="1.333334"),
    ]
    assert main([*args, "--depth-only", "--json"]) == 0
    depth = json.loads(capsys.readouterr().out)
    assert depth["checked_checkpoints"] == dict(depth=4, orders=0, priority=0, owners=0)
    assert depth["sampling"]["skipped_events"] == 0


def test_coarse_export_can_only_match_matching_sample_indexes(tmp_path, capsys):
    from tracebook.conformance.cli import main

    args = _args(_reference(tmp_path, capsys, 2), "coarse")
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sampling"]["skipped_events"] == 2
    assert report["checkpoints"] == 2 and report["last_index"] == 4
    assert report["first_difference"] is None and "unsampled_events" in report["unchecked"]
    assert main(_args(_reference(tmp_path, capsys, 1), "coarse")) == 2
    err = capsys.readouterr()
    assert "expected event index 1, actual 2" in err.err and not err.out


def _repeat_trace(tmp_path, cycles, *, last_owner=None):
    from integrations.snapshot_exports.series.inputs import commands

    events = tmp_path / "events.jsonl"
    with events.open("w") as stream:
        for order in commands(cycles, last_owner=last_owner):
            print(json.dumps(order), file=stream)
    return events


def test_repeated_go_workload_keeps_first_difference_and_counts_late_recoveries(
    pinned_engine, tmp_path, capsys
):
    from tracebook.conformance.cli import main

    cycles = 256
    events = _repeat_trace(tmp_path, cycles)

    for mode, period in [("fine", 1), ("coarse", 2)]:
        with (tmp_path / f"{mode}.jsonl").open("wb") as output:
            subprocess.run(  # nosec B603
                [pinned_engine, mode, str(cycles)], stdout=output, timeout=15, check=True
            )
        path = _reference(tmp_path, capsys, period, events)
        args = _args(path, mode, tmp_path)
        assert main([*args, "--json"]) == (1 if mode == "fine" else 0)
        report = json.loads(capsys.readouterr().out)
        assert report["last_index"] == 1024 and report["last_matches"]
        assert report["checkpoints"] == 1024 // period
        if mode == "fine":
            assert report["different_checkpoints"] == 256
            assert report["first_difference"]["index"] == 3
            assert report["first_difference"]["next_match"] == 4
            assert report["sampling"]["skipped_events"] == 0
        else:
            assert report["different_checkpoints"] == 0
            assert report["sampling"]["skipped_events"] == 512


def test_series_guide_shows_the_guarded_diff_verbatim(tmp_path, capsys):
    from tracebook.conformance.cli import main

    args = _args(_reference(tmp_path, capsys, 1), "fine")
    assert main([*args, "--expect-last", "4"]) == 1
    out = capsys.readouterr().out
    guide = (ROOT / "docs/snapshots-series.md").read_text(encoding="utf-8")
    assert f"```text\n{out}```" in guide
    args = _args(_reference(tmp_path, capsys, 2), "coarse")
    assert main([*args, "--expect-last", "4"]) == 0
    assert "2 sampled, 2 skipped" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["fine", "coarse"])
def test_go_order_arguments_hash_to_the_same_inputs_as_the_normalized_trace(pinned_engine, mode):
    from tracebook.conformance.model import trace_sha256
    from tracebook.events import load_market_events

    events = load_market_events(EXAMPLES / "pro-rata.jsonl")
    observed = subprocess.check_output(  # nosec B603
        [pinned_engine, "--input-digests", mode], timeout=10
    )
    frames = list(map(json.loads, observed.splitlines()))
    for frame in frames:
        assert frame.pop("input_sha256") == trace_sha256(events[: frame["index"]])
    original = (EXAMPLES / f"{mode}.jsonl").read_bytes()
    assert frames == list(map(json.loads, original.splitlines()))


@pytest.mark.parametrize(("mode", "period"), [("fine", 1), ("coarse", 2)])
def test_rehash_pinned_go_exports_and_detect_a_changed_last_buyer_with_identical_books(
    pinned_engine, tmp_path, capsys, mode, period
):
    from tracebook.conformance.cli import main
    from tracebook.conformance.model import trace_sha256
    from tracebook.events import load_market_events

    cycles = 256
    events = _repeat_trace(tmp_path, cycles)
    with (tmp_path / f"{mode}.jsonl").open("wb") as output:
        subprocess.run(  # nosec B603
            [pinned_engine, "--input-digests", mode, str(cycles)],
            stdout=output,
            timeout=15,
            check=True,
        )
    path = _reference(tmp_path, capsys, period, events, digests=True)
    args = [*_args(path, mode, tmp_path), "--input-trace", str(events), "--json"]
    assert main(args) == (1 if mode == "fine" else 0)
    report = json.loads(capsys.readouterr().out)
    assert report["input_digests"] == dict(
        mode="rehashed",
        trace_events=1024,
        hashed_events=1024,
        checkpoints=1024 // period,
        last_sha256=trace_sha256(load_market_events(events)),
    )
    assert report["last_matches"]
    assert report["different_checkpoints"] == (256 if mode == "fine" else 0)
    before = list(map(json.loads, path.read_text().splitlines()))

    # The last incoming order consumes both residuals. Changing its owner
    # cannot be seen in a subsequent resting book with this STP configuration.
    _repeat_trace(tmp_path, cycles, last_owner=104)
    _reference(tmp_path, capsys, period, events, digests=True)
    after = list(map(json.loads, path.read_text().splitlines()))
    assert before[:-1] == after[:-1]
    assert before[-1]["state"] == after[-1]["state"]
    assert before[-1]["input_sha256"] != after[-1]["input_sha256"]
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "event checkpoint 1024: actual input_sha256" in err


def test_independent_series_generator_preserves_original_commands_and_limits_the_control(capsys):
    from integrations.snapshot_exports.series.inputs import main

    expected = list(map(json.loads, (EXAMPLES / "pro-rata.jsonl").read_bytes().splitlines()))
    main(["2"])
    valid = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert valid == expected + [dict(row, order_id=row["order_id"] + 4) for row in expected]
    main(["2", "--last-owner", "104"])
    altered = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert altered == valid[:-1] + [dict(valid[-1], owner=104)]
    for count in ("0", "-1", str(2**32)):
        with pytest.raises(SystemExit):
            main([count])
        assert not capsys.readouterr().out
