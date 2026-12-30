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
