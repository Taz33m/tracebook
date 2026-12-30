"""Load independent, hand-written challenges outside the generated starter."""

from pathlib import Path

from tracebook.events import load_market_events
from tracebook.scaffold.checks import Check


def challenges() -> tuple[Check, ...]:
    root = Path(__file__).with_name("holdout")
    return tuple(
        Check(path.stem, "Independent control trace", tuple(load_market_events(path)))
        for path in sorted(root.glob("*.jsonl"))
    )
