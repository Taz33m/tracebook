"""Reference-backed mirror revisions for the L3 regression walkthrough."""

import argparse
from dataclasses import replace

from tracebook.book_replay import (
    EngineMetadata,
    ReferenceBookReplayAdapter,
    serve_book_replay_stdio,
)


class ProbeMirror(ReferenceBookReplayAdapter):
    """Model two distinct bugs in the adapter's conversion of simulated fills."""

    def __init__(self, config, revision):
        super().__init__(config)
        self.metadata = EngineMetadata("example-probe-mirror", "1", "Python", revision=revision)

    def apply(self, event, index):
        result = super().apply(event, index)
        if event.op != "probe":
            return result
        if self.metadata.revision == "first-per-price":
            # A level can have several fills because the mirror walks individual orders.
            levels = {}
            for fill in result.fills:
                levels.setdefault(fill.price, fill)
            return replace(result, fills=tuple(levels.values()))
        if self.metadata.revision == "skip-first":
            return replace(result, fills=result.fills[1:])
        # The baseline and corrected conversion preserve every FIFO segment.
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", choices=["baseline", "first-per-price", "skip-first", "fixed"])
    args = parser.parse_args()
    raise SystemExit(serve_book_replay_stdio(lambda config: ProbeMirror(config, args.revision)))
