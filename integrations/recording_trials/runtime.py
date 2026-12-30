"""Load only the pinned upstream runtime for the optional live comparison."""

from __future__ import annotations

import hashlib
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .sessions import REVISION, Session

# Verify the runtime separately from the CSVs. Neither untracked modules nor
# bytecode from the user's checkout participate in the live import.
_PINS = """\
75a11da44c802486bc6f65640aa48a730f0f684c5c07a42ba3cd1735eb3fb070 config/__init__.py
db70fc2971ad1019c521923370204a72415e131b2dfdf605c05ee307d28ddada config/configuration_yaml.py
43a2a486ec1ba0ec312bf51c12319bb84365957ec3c4fa670b70fd9669f8c294 config/liq_bands.yml
6c73c5a0e350f513043f30298532a3493f8d71bec486953f960552741811febd config/trades_bands.yml
de29a3f613de72de8e789f627cb7d26d75fffec2eb365016f94a72aed2ffd7e7 marketsimulator/__init__.py
45d1a654a0d027fb797165e8462c631220871a2969cc7e2044b131eefa6569a9 marketsimulator/asks.py
7da744aae38685c861b3989a81907e334891106af95d67e462a783c2d94ddbcd marketsimulator/bids.py
0e2339acfd05f31e6ce4d60d34fa04a32921ce49f26ccf2ed450b96bf6fcad1e marketsimulator/gateway.py
e8e9126126451389c2d96aed964311e98c8f95a30f60dc0e94ac0d77c848daae marketsimulator/order.py
2bdf6356ebba746d2d53fa75989d5e69e759b8d79ad1dc46a431e0b0e6f9e6e9 marketsimulator/orderbook.py
659cfd1c655cb7b1e40441a6e7563444a85c042cceef36d606511d1aa3bf60d4 marketsimulator/pricelevel.py
e0a0376bdb5e029fa74321f2142b642644bb277ac04326deb019d4d72335fee4 marketsimulator/prices_idx.py
67273d7c89f6a6d64c228ede5cdb0278a4cbf396e0119daa091e4c988e216163 marketsimulator/side.py
"""
_RUNTIME = {name: digest for digest, name in (row.split() for row in _PINS.splitlines())}


def stage_runtime(checkout: Path, destination: Path) -> None:
    for name, digest in _RUNTIME.items():
        source = checkout / name
        if not source.is_file() or source.stat().st_size > 1024 * 1024:
            raise ValueError(f"missing or oversized upstream file {name}")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected upstream bytes for {name}, expected {REVISION}")
        output = destination / name
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_bytes(data)


@contextmanager
def native_runtime(checkout: Path, captures: dict[Session, bytes]) -> Iterator[tuple[type, type]]:
    """Import the live gateway and matcher only on explicit request."""
    packages = {"marketsimulator", "config"}
    if any(name.partition(".")[0] in packages for name in sys.modules):
        raise ValueError("start a fresh interpreter to avoid cached upstream modules")
    with tempfile.TemporaryDirectory(prefix="recording-trial-") as tmp:
        root = Path(tmp)
        stage_runtime(checkout, root)
        for session, verified in captures.items():
            path = root / session.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(verified)
        sys.path.insert(0, tmp)
        try:
            try:
                from marketsimulator.gateway import Gateway
                from marketsimulator.orderbook import Orderbook
            except ModuleNotFoundError as exc:
                raise ValueError(
                    f"upstream runtime missing {exc.name!r}. Live and oracle modes require "
                    "NumPy, pandas and PyYAML. Use --mode pinned for the offline digest check."
                ) from None
            yield Gateway, Orderbook
        finally:
            sys.path.remove(tmp)
            for name in tuple(sys.modules):
                if name.partition(".")[0] in packages:
                    del sys.modules[name]
