"""Do not require upstream data, imports or network access for ordinary tests."""

import hashlib

import pytest

from integrations.recording_trials.sessions import SESSIONS, Session


def test_trial_uses_only_the_bytes_that_were_verified(tmp_path):
    body = b"synthetic\n"
    session = Session("example", len(body), hashlib.sha256(body).hexdigest())
    path = tmp_path / session.path
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    read = session.read(tmp_path)
    for altered in (body[:-1], body + b"!", body.upper()):
        path.write_bytes(altered)
        with pytest.raises(ValueError, match="differs from pinned bytes"):
            session.read(tmp_path)
    assert read == body


def test_missing_benchmark_is_not_silently_replaced(tmp_path):
    for session in SESSIONS:
        with pytest.raises(ValueError, match="missing.*PythonMatchingEngine"):
            session.read(tmp_path)


def test_one_review_keeps_side_codes_delta_and_cancel_semantics_separate():
    from io import BytesIO
    from integrations.recording_trials.sessions import DIALECT, reviewed_mapping
    from tracebook.recording import translate_recording, validate_mapping

    source = (
        b"ordtype;uid;is_buy;qty;price;timestamp\n"
        b"new;17;False;15;21.25;2019-05-23 01:00:00.100\n"
        b"modif;17;;4;;2019-05-23 01:00:00.101\n"
        b"cancel;17;;11;;2019-05-23 01:00:00.102\n"
    )
    for session in SESSIONS:
        mapping = reviewed_mapping(session)
        validate_mapping(mapping, input_format=DIALECT)
        new, modify, cancel = translate_recording(BytesIO(source), mapping, input_format=DIALECT)
        assert new.symbol == session.ticker.upper()
        assert new.side.name == "SELL"
        assert (new.timestamp_ns, new.quantity) == (3600100000000, 15)
        assert (modify.op, modify.quantity) == ("reduce", 4)
        assert (cancel.op, cancel.quantity) == ("cancel", None)


def test_runtime_pin_checks_before_import_and_excludes_local_extras(tmp_path, monkeypatch):
    from integrations.recording_trials import runtime

    body = b'raise RuntimeError("should never be executed while staging")'
    monkeypatch.setattr(runtime, "_RUNTIME", {"mod.py": hashlib.sha256(body).hexdigest()})
    source = tmp_path / "source"
    source.mkdir()
    (source / "other.py").write_bytes(body)
    with pytest.raises(ValueError, match="missing"):
        runtime.stage_runtime(source, tmp_path / "out")
    (source / "mod.py").write_bytes(body + b"# changed")
    with pytest.raises(ValueError, match="unexpected upstream bytes"):
        runtime.stage_runtime(source, tmp_path / "out")
    (source / "mod.py").write_bytes(body)
    runtime.stage_runtime(source, tmp_path / "out")
    assert (tmp_path / "out" / "mod.py").read_bytes() == body
    assert not (tmp_path / "out" / "other.py").exists()


def test_oracle_observes_arguments_at_the_native_call_boundary():
    from unittest.mock import Mock
    from integrations.recording_trials.oracle import Dispatch

    engine = Mock()
    observer = Dispatch(engine)
    request = dict(is_mine=False, is_buy=False, uid=13, price=104.5, qty=8, timestamp=7)
    observer.send(**request)
    engine.send.assert_called_once_with(**request)
    new = observer.take("EX", 9)
    assert (new.order_id, new.price, new.quantity, new.side.name, new.timestamp_ns) == (
        13,
        104.5,
        8,
        "SELL",
        9,
    )
    observer.modif(uid=13, qty_down=3)
    engine.modif.assert_called_once_with(uid=13, qty_down=3)
    decrement = observer.take("EX", 10)
    assert (decrement.op, decrement.quantity) == ("reduce", 3)
    observer.cancel(uid=13)
    engine.cancel.assert_called_once_with(uid=13)
    assert observer.take("EX", 11).quantity is None


def test_oracle_requires_one_native_command_per_record():
    from unittest.mock import Mock
    from integrations.recording_trials.oracle import Dispatch

    observer = Dispatch(Mock())
    with pytest.raises(ValueError, match="skipped"):
        observer.take("X", 1)
    with pytest.raises(ValueError, match="boolean side"):
        observer.send(is_mine=False, is_buy="False")
    observer.cancel(uid=2)
    with pytest.raises(ValueError, match="multiple"):
        observer.modif(uid=2, qty_down=1)


def test_fill_oracle_preserves_execution_order_direction_and_source_command():
    from types import SimpleNamespace
    from integrations.recording_trials.oracle import NativeRun
    from integrations.recording_trials.evidence import Fill, compare_fills, fill_digest

    native = NativeRun.__new__(NativeRun)
    native.fills = []
    native.book = SimpleNamespace(
        ntrds=2,
        trades={
            "buy_init": [True, True, False],
            "agg_ord": [8, 8, 9],
            "pas_ord": [5, 6, 8],
            "price": [1.0, 1.0, 2.0],
            "vol": [3.0, 4.0, 1.0],
        },
    )
    native._record_fills(3)
    native.book.ntrds = 3
    native._record_fills(7)
    assert native.fills == [
        Fill(3, 8, 5, 1.0, 3.0),
        Fill(3, 8, 6, 1.0, 4.0),
        Fill(7, 8, 9, 2.0, 1.0),
    ]
    swapped = [native.fills[1], native.fills[0], native.fills[2]]
    assert fill_digest(swapped) != fill_digest(native.fills)
    with pytest.raises(ValueError, match="fill 1 differs in sell_id, quantity"):
        compare_fills(native.fills, swapped)
    with pytest.raises(ValueError, match="expected 3 fills, got 2"):
        compare_fills(native.fills, native.fills[:2])


def test_reference_counts_and_digests_are_complete_for_both_pinned_inputs():
    import json
    from pathlib import Path
    from integrations.recording_trials.evidence import compare_evidence

    path = Path(__file__).parents[1] / "integrations" / "recording_trials" / "expected.json"
    evidence = json.loads(path.read_bytes())
    assert set(evidence) == {s.ticker for s in SESSIONS}
    assert sum(v["commands"] for v in evidence.values()) == 302176
    assert sum(v["fills"] for v in evidence.values()) == 13808
    for pin in evidence.values():
        assert sum(pin["operations"].values()) == pin["commands"]
        for key in ("fills_sha256", "trace_sha256"):
            assert len(bytes.fromhex(pin[key].removeprefix("sha256:"))) == 32
            with pytest.raises(ValueError, match=key):
                compare_evidence(pin, {**pin, key: "changed"})


def test_trial_accepts_a_matching_miniature_and_rejects_wrong_fill_order():
    from tracebook.conformance.model import trace_sha256
    from tracebook.events import MarketEvent
    from integrations.recording_trials.evidence import Fill, fill_digest
    from integrations.recording_trials.trial import evaluate

    session = SESSIONS[0]
    data = (
        b"ordtype;uid;is_buy;qty;price;timestamp\n"
        b"new;1;True;5;1.1256;2019-05-23 00:00:00.000000001\n"
        b"modif;1;;1;;2019-05-23 00:00:00.000000002\n"
        b"new;2;False;3;1.1256;2019-05-23 00:00:00.000000003\n"
        b"cancel;1;;1;;2019-05-23 00:00:00.000000004\n"
    )
    events = [
        MarketEvent("new", "ANA", 1, "BUY", price=1.1256, quantity=5, timestamp_ns=1),
        MarketEvent("reduce", "ANA", 1, quantity=1, timestamp_ns=2),
        MarketEvent("new", "ANA", 2, "SELL", price=1.1256, quantity=3, timestamp_ns=3),
        MarketEvent("cancel", "ANA", 1, timestamp_ns=4),
    ]
    expected = {
        "commands": 4,
        "operations": {"new": 2, "reduce": 1, "cancel": 1},
        "trace_sha256": trace_sha256(events),
        "fills": 1,
        "fills_sha256": fill_digest([Fill(3, 1, 2, 1.1256, 3.0)]),
        "active": 0,
    }
    assert evaluate(session, data, expected) == expected
    with pytest.raises(ValueError, match="fills_sha256"):
        evaluate(
            session, data, dict(expected, fills_sha256=fill_digest([Fill(3, 2, 1, 1.1256, 3.0)]))
        )
    with pytest.raises(ValueError, match="trace_sha256"):
        evaluate(session, data.replace(b"modif;1;;1", b"modif;1;;2"), expected)
    with pytest.raises(ValueError, match="vocabulary"):
        evaluate(session, data.replace(b"modif", b"amend"), expected)


@pytest.mark.parametrize("mode", ["pinned", "live", "oracle"])
def test_trial_cli_requires_verified_input_before_native_import(tmp_path, capsys, mode):
    from integrations.recording_trials.__main__ import main

    assert main([str(tmp_path), "--mode", mode, "--session", "san"]) == 2
    out, err = capsys.readouterr()
    assert "missing data/historic_orders/orders-san" in err and not out


def test_default_trial_does_not_import_or_launch_upstream(tmp_path, monkeypatch, capsys):
    import json
    from integrations.recording_trials import __main__ as cli

    def unexpected(*args):
        pytest.fail("pinned mode requested a live runtime")

    monkeypatch.setattr(cli, "native_runtime", unexpected)
    monkeypatch.setattr(Session, "read", lambda *_: b"verified")
    monkeypatch.setattr(cli, "evaluate", lambda session, data, pin, native: pin)
    assert cli.main([str(tmp_path), "--session", "ana"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "pinned"
    assert list(payload["sessions"]) == ["ana"]


def test_negative_controls_require_the_correct_failure_and_event(monkeypatch):
    from tracebook.events import MarketEvent
    from integrations.recording_trials import trial

    data = (
        b"ordtype;uid;is_buy;qty;price;timestamp\n"
        b"new;1;True;5;1.1256;2019-05-23 00:00:00.000000001\n"
        b"modif;1;;1;;2019-05-23 00:00:00.000000002\n"
    )
    expected = [
        MarketEvent("new", "ANA", 1, "BUY", price=1.1256, quantity=5, timestamp_ns=1),
        MarketEvent("reduce", "ANA", 1, quantity=1, timestamp_ns=2),
    ]
    assert trial.negative_controls(SESSIONS[0], data, expected) == {
        "reversed_side": 1,
        "replace_instead_of_reduce": 2,
        "wrong_clock_origin": 1,
    }
    with pytest.raises(ValueError, match="unexpected failure"):
        trial.negative_controls(SESSIONS[0], data.replace(b"True", b"INVALID"), expected)
    monkeypatch.setattr(trial, "check_recording", lambda *a, **kw: {})
    with pytest.raises(ValueError, match="incorrect mapping passed"):
        trial.negative_controls(SESSIONS[0], data, expected)


def test_export_reviewed_mapping_requires_one_pinned_input(tmp_path, monkeypatch, capsys):
    import json
    from integrations.recording_trials import __main__ as cli
    from tracebook.recording import validate_mapping
    from integrations.recording_trials.sessions import DIALECT

    args = [str(tmp_path), "--mode", "mapping"]
    assert cli.main(args) == 2
    assert "one --session" in capsys.readouterr().err
    args += ["--session", "ana"]
    assert cli.main(args) == 2
    out, err = capsys.readouterr()
    assert "orders-ana-" in err and not out
    monkeypatch.setattr(Session, "read", lambda *_: b"verified")
    assert cli.main(args) == 0
    draft = json.loads(capsys.readouterr().out)
    validate_mapping(draft, input_format=DIALECT)
    assert all(v["fields"]["symbol"] == {"constant": "ANA"} for v in draft["variants"])


def test_native_run_discards_warmup_and_observes_each_dispatch_once():
    from types import SimpleNamespace
    from integrations.recording_trials.oracle import NativeRun, measure_native

    class Stamp:
        def __init__(self, index):
            self.value = index

        def __sub__(self, origin):
            assert origin.hour == 0
            return self

    class Gateway:
        def __init__(self, **kwargs):
            self.ob = SimpleNamespace(ntrds=12)
            self.hist_orders = [1, 2]

        def _send_to_orderbook(self, row, is_mine):
            self.ob_time = Stamp(row)
            if row == 1:
                self.ob.send(uid=1, is_mine=is_mine, is_buy=True, price=1.2, qty=10)
            else:
                self.ob.cancel(uid=1)

    class Book:
        def __init__(self, **kwargs):
            self.trades = {}
            self.ntrds = 0
            self._orders = {}

        def send(self, **kwargs):
            self._orders[kwargs["uid"]] = SimpleNamespace(active=True)

        def cancel(self, uid):
            self._orders[uid].active = False

    run = NativeRun(SESSIONS[0], Gateway, Book)
    result = measure_native(run)
    assert result["commands"] == 2 and result["operations"] == {"new": 1, "cancel": 1}
    assert result["active"] == result["fills"] == 0
    assert [event.timestamp_ns for event in run.prefix] == [1, 2]
    with pytest.raises(ValueError, match="already consumed"):
        measure_native(run)


def test_native_runtime_rejects_preloaded_packages_and_cleans_up_missing_dependencies(
    tmp_path, monkeypatch
):
    import sys
    from integrations.recording_trials import runtime

    # Simulate an isolated upstream package with an unavailable dependency.
    files = {
        "marketsimulator/__init__.py": b"",
        "marketsimulator/gateway.py": b"import missing_recording_trial_dependency\n",
    }
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    monkeypatch.setattr(
        runtime,
        "_RUNTIME",
        {name: hashlib.sha256(body).hexdigest() for name, body in files.items()},
    )
    before_path = sys.path.copy()
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "config", object())
        with pytest.raises(ValueError, match="cached upstream modules"):
            with runtime.native_runtime(tmp_path, {}):
                pytest.fail("cache collision went undetected")
    for name in tuple(sys.modules):
        if name.partition(".")[0] in {"marketsimulator", "config"}:
            monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ValueError, match="missing_recording_trial_dependency.*--mode pinned"):
        with runtime.native_runtime(tmp_path, {}):
            pytest.fail("missing dependency went undetected")
    assert sys.path == before_path
    assert "marketsimulator" not in sys.modules
