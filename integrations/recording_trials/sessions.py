"""Two independently pinned inputs from the same upstream benchmark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

REVISION = "f94150294a85d7b415ca4518590b5a661d6f9958"
DIALECT = "csv-semicolon"


@dataclass(frozen=True)
class Session:
    ticker: str
    length: int
    sha256: str

    @property
    def path(self) -> Path:
        return Path("data/historic_orders") / f"orders-{self.ticker}-2019-5-23.csv"

    def read(self, checkout: Path) -> bytes:
        source = checkout / self.path
        if not source.is_file():
            raise ValueError(f"missing {self.path} from PythonMatchingEngine {REVISION}")
        with source.open("rb") as handle:
            data = handle.read(self.length + 1)
        if len(data) != self.length or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"{self.path} differs from pinned bytes at {REVISION}")
        return data


SESSIONS = (
    Session("ana", 1_229_346, "21261f1dc8930c7fccfa50ed3f53cf7bbfa97c14925942598f0b6c510c4fbe74"),
    Session("san", 13_435_822, "a54b6e9178433b20f4e0bc2bea6eaab618ec1f628952db35049af94b47020d01"),
)


def reviewed_mapping(session: Session) -> dict:
    """A single review for both files. Only the externally supplied symbol differs."""
    shared = {
        "symbol": {"constant": session.ticker.upper()},
        "order_id": "/uid",
        "timestamp_ns": {"path": "/timestamp", "elapsed_since": "2019-05-23T00:00:00"},
    }
    return {
        "schema_version": 1,
        "reviewed": True,
        "operation_field": "/ordtype",
        "variants": [
            {
                "value": "new",
                "op": "new",
                "quantity_mode": "initial",
                "fields": {
                    **shared,
                    "order_type": {"constant": "LIMIT"},
                    "side": {"path": "/is_buy", "codes": [["True", "BUY"], ["False", "SELL"]]},
                    "quantity": "/qty",
                    "price": "/price",
                },
            },
            {
                "value": "modif",
                "op": "reduce",
                "quantity_mode": "removed",
                "fields": {**shared, "quantity": "/qty"},
            },
            # Gateway.cancel takes only the ID even when the source includes qty.
            {"value": "cancel", "op": "cancel", "fields": shared},
        ],
    }
