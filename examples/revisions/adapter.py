"""Deliberately reject one side so each revision fails exactly one example."""

import sys

from tracebook.conformance import Observation, Outcome, ReferenceEngineAdapter, serve_stdio


class OneSided(ReferenceEngineAdapter):
    def __init__(self, config, blocked):
        super().__init__(
            config, engine_name="one-sided-example", engine_version="reject-" + blocked
        )
        self.blocked = blocked

    def apply(self, event, index):
        if event.op == "new" and event.side.name == self.blocked:
            book = self.snapshot()
            return Observation(
                index, Outcome("rejected", "INVALID_ORDER"), (), book.digest(), book.order_count
            )
        return super().apply(event, index)


if __name__ == "__main__":
    if sys.argv[1:] not in (["BUY"], ["SELL"]):
        raise SystemExit("usage: python adapter.py BUY|SELL")
    raise SystemExit(serve_stdio(lambda config: OneSided(config, sys.argv[1])))
