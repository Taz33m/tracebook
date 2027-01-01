import hashlib
import io
import json
import sys
from decimal import localcontext
from pathlib import Path

import pytest

from tracebook.conformance.cli import main, short_main
from tracebook.recording import RecordingError, check_order_state
from tracebook.snapshots.numbers import units

ICEBERG = Path(__file__).parents[1] / "integrations/scaffold_go/iceberg"
LIVE = dict(
    symbol="X",
    order_id=7,
    status="NEW",
    order_status="NEW",
    total=2,
    filled=0,
    remaining=2,
    resting=1,
)
DONE = dict(LIVE, status="FILLED", order_status="FILLED", filled=2, remaining=0, resting=None)


def encoded(*rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def audit(*rows):
    return check_order_state(io.BytesIO(encoded(*rows)))


def test_real_iceberg_pair_and_machine_report(tmp_path, capsys):
    affected = ICEBERG / "affected.jsonl"
    report = tmp_path / "native.json"
    assert short_main(["check-state", str(affected), "--output", str(report), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data == json.loads(report.read_bytes()) == check_order_state(affected)
    assert data["observations"] == data["orders"] == 5
    assert not data["consistent"]
    assert data["inconsistent_observations"] == 3
    assert data["violations"] == dict(
        status_disagreement=3, terminal_resting=3, terminal_remaining=3
    )
    assert [e["line"] for e in data["examples"]] == [2, 3, 4]
    assert data["examples"][0]["resting"] == "1"
    assert data["examples"][2]["order_status"] == "PARTIALLY_FILLED"
    assert main(["check-state", str(ICEBERG / "control.jsonl")]) == 0
    assert "0/5 inconsistent observations" in capsys.readouterr().out


def test_partial_trade_and_refill_are_live_even_when_peak_resets():
    partial = dict(LIVE, filled=1, remaining=1, status="PARTIALLY_FILLED")
    assert audit(LIVE, partial, DONE, DONE)["consistent"]


def test_withdrawal_cancel_and_rejection():
    reduced = dict(LIVE, withdrawn=1, remaining=1)
    cancelled = dict(
        reduced, status="CANCELED", order_status="CANCELLED", resting=None, remaining=0, withdrawn=2
    )
    assert audit(LIVE, reduced, cancelled)["consistent"]
    assert audit(dict(cancelled, status="REJECTED", order_status="REJECTED"))["consistent"]
    assert audit(reduced, dict(DONE, filled=1, withdrawn=1))["consistent"]


@pytest.mark.parametrize(
    "row,code",
    [
        (dict(LIVE, resting=None), "active_missing"),
        (dict(LIVE, remaining=0, filled=2), "active_empty"),
        (dict(LIVE, resting=0), "invalid_visible_quantity"),
        (dict(LIVE, resting=3), "invalid_visible_quantity"),
        (dict(LIVE, status="PARTIALLY_FILLED"), "partial_without_trade"),
        (dict(DONE, filled=0, withdrawn=2), "filled_without_trade"),
        (dict(DONE, filled=3), "overfill"),
        (dict(DONE, status="REJECTED", order_status="REJECTED"), "rejected_with_trade"),
        (dict(DONE, status="CANCELLED", order_status="CANCELLED"), "cancelled_without_withdrawal"),
        (dict(DONE, resting=1), "terminal_resting"),
        (dict(DONE, order_status="NEW"), "status_disagreement"),
        (dict(DONE, filled=1, remaining=1), "terminal_remaining"),
        (dict(LIVE, total=3), "quantity_mismatch"),
    ],
)
def test_single_row_invariants(row, code):
    result = audit(row)
    assert result["violations"][code] == 1 and result["inconsistent_observations"] == 1


def test_terminal_observation_survives_a_reopening_and_another_fill():
    later = dict(DONE, total=3, filled=3)
    report = audit(DONE, dict(LIVE, filled=2, total=4), later)
    assert report["violations"]["reopened"] == 1
    assert report["violations"]["fill_after_terminal"] == 1
    assert report["violations"]["terminal_quantity_changed"] == 2
    assert report["examples"][1]["previous_line"] == 1
    assert report["examples"][1]["previous_filled"] == "2"
    assert "terminal_changed" in audit(DONE, dict(DONE, status="REJECTED"))["violations"]


def test_cumulative_amounts_and_scoped_identity():
    first = dict(LIVE, filled=1, total=4, withdrawn=1)
    assert audit(first, LIVE)["violations"] == dict(
        total_regressed=1, fill_regressed=1, withdrawal_regressed=1
    )
    separated = audit(
        DONE, dict(LIVE, symbol="Y"), dict(LIVE, session="other"), dict(LIVE, order_id="07")
    )
    assert separated["orders"] == 4 and separated["consistent"]
    assert "reopened" in audit(DONE, dict(LIVE, order_id="7"))["violations"]


def test_exact_numbers_source_digest_and_physical_lines():
    data = b"\xef\xbb\xbf\n" + encoded(
        dict(
            LIVE,
            order_id=9007199254740993,
            total=0.3,
            filled=0.1,
            remaining=0.2,
            withdrawn="0E-9",
            resting="0.2000000000000000001",
        )
    )
    with localcontext() as ctx:
        ctx.prec = 2
        r = check_order_state(io.BytesIO(data))
    assert r["source_sha256"] == "sha256:" + hashlib.sha256(data).hexdigest()
    assert r["violations"] == {"invalid_visible_quantity": 1}
    assert r["examples"][0]["order_id"] == "9007199254740993"
    assert r["examples"][0]["line"] == 2
    assert r["examples"][0]["resting"] == "0.2000000000000000001"
    with pytest.raises(ValueError):
        units("0", "still a positive snapshot field")


@pytest.mark.parametrize(
    "entry",
    [
        b"",
        b"  \n",
        b"[]",
        b"{}",
        b'{"id":1,"id":2}',
        b'{"id":NaN}',
        b"\xff",
        b"[" * 1100 + b"]" * 1100,
        b" " * 1048577,
        encoded(dict(LIVE, extra=0)),
        encoded(dict(LIVE, order_id=True)),
        encoded(dict(LIVE, order_id=" ")),
        encoded(dict(LIVE, symbol=" X")),
        encoded(dict(LIVE, session=None)),
        encoded(dict(LIVE, status=[])),
        encoded(dict(LIVE, order_status="unmapped")),
        encoded(dict(LIVE, filled=False)),
        encoded(dict(LIVE, total=0)),
        encoded(dict(LIVE, remaining=-1)),
        encoded(dict(LIVE, filled="1e-65")),
        encoded(dict(LIVE, resting="Infinity")),
        encoded({k: v for k, v in LIVE.items() if k != "resting"}),
    ],
)
def test_malformed_is_an_input_error(entry):
    with pytest.raises(RecordingError):
        check_order_state(io.BytesIO(entry))


def test_late_invalid_record_wins_and_never_creates_report(tmp_path, capsys):
    path = tmp_path / "observations.jsonl"
    path.write_bytes(encoded(dict(DONE, resting=2)) + b"\n{")
    dest = tmp_path / "results.json"
    assert main(["check-state", str(path), "--output", str(dest)]) == 2
    out = capsys.readouterr()
    assert not out.out and "line 3" in out.err and not dest.exists()
    path.write_bytes(encoded(LIVE))
    assert main(["check-state", str(path), "--output", str(path)]) == 2
    assert path.read_bytes() == encoded(LIVE)


def test_pipe_and_capped_examples(monkeypatch, capsys):
    data = encoded(*(dict(DONE, order_id=i, resting=1) for i in range(12)))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
    assert short_main(["check-state", "-"]) == 1
    output = capsys.readouterr().out
    assert "12/12" in output and "2 more inconsistent" in output
    assert "line 1  X order 0" in output and "terminal_resting" in output


@pytest.mark.parametrize("engine", ["geseq", "node"])
def test_live_maker_capture_and_faults(engine):
    samples = Path(__file__).parents[1] / "src/tracebook/recording/samples"
    path = samples / f"{engine}.jsonl"
    rows = [json.loads(row) for row in path.read_bytes().splitlines()]
    clean = check_order_state(path)
    assert clean["observations"] == 6 and clean["orders"] == 2 and clean["consistent"]
    assert [r["status"] for r in rows] == [
        "NEW",
        "PARTIALLY_FILLED",
        "FILLED",
        "NEW",
        "PARTIALLY_FILLED",
        "CANCELLED",
    ]
    assert [int(r["filled"]) for r in rows] == [0, 2, 5, 0, 2, 2]
    assert [int(r["withdrawn"]) for r in rows] == [0, 0, 0, 0, 0, 3]
    # Inject faults only in memory. No upstream issue is inferred.
    first = audit(rows[0], dict(rows[1], status="FILLED"), rows[2])
    assert first["violations"]["fill_after_terminal"] == 1
    assert first["violations"]["terminal_resting"] == 1
    assert first["examples"][1]["previous_line"] == 2
    second = audit(*rows[:5], dict(rows[5], resting=3))
    assert second["violations"] == {"terminal_resting": 1, "invalid_visible_quantity": 1}
