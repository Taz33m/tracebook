"""An observed row may use an opaque order, opaque participant, or both."""

import json

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._identifiers import IdentifierTable
from tracebook.recording._reconcile import _Numbering, _projection
from tracebook.snapshots.columns import Projection
from tracebook.snapshots.read import parse_json


def _spec(*fields):
    tables = {field: IdentifierTable() for field in fields}
    for field, tokens in {"order_id": ["old", "02", "2"], "owner": ["other", "-1"]}.items():
        if field in tables:
            for token in tokens:
                tables[field].number(token)
    return _projection(
        _Numbering(3, tables), Projection(fields={"order_id": "client", "owner": "desk"})
    )


def _book(client, desk):
    return json.dumps(
        [dict(symbol="X", side="sell", quantity=3, price=1, client=client, desk=desk)]
    )


@pytest.mark.parametrize(
    ("fields", "native", "normalized"),
    [
        (["order_id"], ("2", -1), ("3", "-1")),
        (["owner"], ("2", "-1"), ("2", "2")),
        (["order_id", "owner"], ("02", "-1"), ("2", "2")),
    ],
)
def test_each_selected_field_uses_its_own_recording_namespace(fields, native, normalized):
    snapshot = parse_json(_book(*native), _spec(*fields))
    [(order,)] = snapshot.levels.values()
    assert (order.order_id, order.owner) == normalized


@pytest.mark.parametrize(
    ("fields", "native", "failed"),
    [
        (["order_id", "owner"], (2, "-1"), "order_id"),
        (["order_id", "owner"], ("02", -1), "owner"),
        (["order_id", "owner"], ("private", "-1"), "order_id"),
        (["order_id", "owner"], ("02", "private"), "owner"),
        (["order_id", "owner"], ("other", "-1"), "order_id"),
        (["order_id", "owner"], ("02", "02"), "owner"),
        (["owner"], ("02", "-1"), "order_id"),
        (["order_id"], ("02", "01"), "owner"),
    ],
)
def test_no_invented_ids_namespace_substitution_or_numeric_fallback(fields, native, failed):
    with pytest.raises(RecordingError, match=rf"\$\[0\]\.{failed}:") as exc:
        parse_json(_book(*native), _spec(*fields))
    assert "private" not in str(exc.value)
