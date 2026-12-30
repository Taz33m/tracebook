"""Check the historical change in the observed output, independent of pass counts."""

import json
import sys
from pathlib import Path


def check(directory: Path) -> None:
    data = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    (case,) = data["cases"]
    reduction = case["reduction"]
    if (
        not reduction["verified"]
        or not reduction["one_minimal"]
        or reduction["retained_positions"] != [3, 4, 5, 6]
    ):
        raise ValueError("expected the four triggering orders with both symptoms preserved")
    for pair, index in [(case, 6), (reduction["comparison"], 4)]:
        if pair["status"] != "changed_failure":
            raise ValueError("both builds must fail differently")
        for side, field, reference, observed in [
            ("baseline", "$.observation.trades", 1, 0),
            ("candidate", "$.state.books[0].asks", 1, 2),
        ]:
            diff = pair[side]["divergence"]
            if (diff["event_index"], diff["path"], diff["reference"], diff["candidate"]) != (
                index,
                field,
                reference,
                observed,
            ):
                raise ValueError(f"unexpected {side} symptom at event {index}")
    print(f"Verified the missing execution and extra ask. Open {directory}/README.md")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
