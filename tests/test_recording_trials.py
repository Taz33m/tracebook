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
