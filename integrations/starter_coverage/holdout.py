"""Load independent, hand-written challenges outside the generated starter."""

from pathlib import Path

from tracebook.events import load_market_events
from tracebook.scaffold.checks import Check

# Keep the comparison set fixed even if someone drops another trace into the directory.
_ROOT = Path(__file__).with_name("holdout")
_NAMES = ("amend", "depth", "downsize", "markets", "rejected", "time")


def challenges() -> tuple[Check, ...]:
    return tuple(
        Check(name, "Independent control trace", tuple(load_market_events(_ROOT / f"{name}.jsonl")))
        for name in _NAMES
    )
