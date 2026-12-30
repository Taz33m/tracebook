"""Bind this file to your engine. Keep stdout for Tracebook's protocol."""

from typing import Iterable

from tracebook.conformance.model import BookSnapshot, ConformanceConfig, EngineMetadata
from tracebook.conformance.protocol import serve_stdio
from tracebook.events import MarketEvent
from tracebook.scaffold.runtime import Binding, Result


class Engine(Binding):
    # TODO Use the native name and version. Include revision and snapshot_id when pinned.
    metadata = EngineMetadata("unbound", "development", "Python")

    def __init__(self, config: ConformanceConfig):
        super().__init__(config)
        # TODO Start an empty native session. Reject unsupported settings here.

    def submit(self, event: MarketEvent) -> Result:
        # TODO Translate the order, preserve the native execution sequence and source IDs.
        raise NotImplementedError("engine.py: implement submit")

    def cancel(self, event: MarketEvent) -> Result:
        # TODO Map an inactive ID to the native rejection.
        raise NotImplementedError("engine.py: implement cancel")

    def reduce(self, event: MarketEvent) -> Result:
        # TODO Remove event.quantity, retaining priority for a partial reduction.
        raise NotImplementedError("engine.py: implement reduce")

    def replace(self, event: MarketEvent) -> Result:
        # TODO A supplied quantity is the new absolute size. Preserve omitted fields.
        raise NotImplementedError("engine.py: implement replace")

    def clear(self, event: MarketEvent) -> Result:
        # TODO Clear only the supplied symbol.
        raise NotImplementedError("engine.py: implement clear")

    def books(self) -> Iterable[BookSnapshot]:
        # TODO Read the native resting queue at each price, including partially filled orders.
        raise NotImplementedError("engine.py: implement books")


if __name__ == "__main__":
    raise SystemExit(serve_stdio(Engine))
