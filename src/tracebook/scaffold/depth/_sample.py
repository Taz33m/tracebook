"""Sample the explicit native snapshot at every accepted insertion."""

from __future__ import annotations

from ...conformance.external import AdapterProtocolError
from ...conformance.model import BookState, Observation
from ...conformance.protocol import EngineAdapter
from ...events import MarketEvent


def timed_out(error: Exception) -> bool:
    return isinstance(error, TimeoutError) or (
        isinstance(error, AdapterProtocolError) and str(error).startswith("candidate timed out ")
    )


class Reader:
    """Expose one checked read per event to the normal conformance comparator."""

    def __init__(self, adapter: EngineAdapter):
        self.adapter = adapter
        self.metadata = adapter.metadata
        self.state: BookState | None = None
        self.phase = "start"
        self.inconsistent = False
        self.timeout_phase: str | None = None

    def apply(self, event: MarketEvent, index: int) -> Observation:
        try:
            return self._read(event, index)
        except Exception as error:
            if timed_out(error):
                self.timeout_phase = self.phase
            raise

    def _read(self, event: MarketEvent, index: int) -> Observation:
        self.phase = "event"
        self.state = None
        observation = self.adapter.apply(event, index)
        if not isinstance(observation, Observation) or observation.index != index:
            raise AdapterProtocolError(f"expected observation at event {index}")
        if observation.outcome.status != "applied" or observation.trades:
            # An outcome or execution difference already explains this event.
            return observation
        self.phase = "snapshot"
        state = self.adapter.snapshot()
        if not isinstance(state, BookState):
            raise AdapterProtocolError("candidate snapshot must return BookState")
        self.state = state
        if state.order_count != observation.resting_order_count:
            self.inconsistent = True
            raise AdapterProtocolError(
                f"observation reports {observation.resting_order_count} orders, "
                f"snapshot contains {state.order_count}"
            )
        if state.digest() != observation.state_hash:
            self.inconsistent = True
            raise AdapterProtocolError("candidate state_hash does not describe its snapshot")
        return observation

    def snapshot(self) -> BookState:
        # run_conformance may localize the difference or inspect final state.
        # Reuse the very snapshot whose hash and count were just checked.
        if self.state is None:
            raise AdapterProtocolError("no current snapshot available")
        return self.state

    def close(self) -> None:
        try:
            self.adapter.close()
        except Exception as error:
            if timed_out(error) and self.timeout_phase is None:
                self.timeout_phase = "close"
            raise
