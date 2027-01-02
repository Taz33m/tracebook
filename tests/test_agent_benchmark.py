"""The published benchmark tables must match the files they describe."""

import csv
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "integrations/agent_benchmark"


def table(name):
    with (KIT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_run_has_its_submissions():
    runs = table("runs.csv")
    expected = set()
    for row in runs:
        if row["part"] == "1":
            expected.add(f"{row['run']}.go.txt")
            continue
        hits = 1 if row["found"] == "yes" else 0
        claims = hits + int(row["other_defects"]) + int(row["false_alarms"])
        expected.update(f"{row['run']}-{n}.go.txt" for n in range(1, claims + 1))
    assert {path.name for path in (KIT / "submissions").iterdir()} == expected


def test_both_arms_cover_the_same_cases():
    cases = {path.stem for path in (KIT / "patches").glob("*.patch")}
    cases -= {"corrected", "other-defects"}
    for part, expected in (("1", cases), ("2", cases | {"clean"})):
        for arm in ("plain", "tracebook"):
            found = [r["case"] for r in table("runs.csv") if (r["part"], r["arm"]) == (part, arm)]
            assert sorted(found) == sorted(expected)
    assert {row["case"] for row in table("campaigns.csv")} == cases | {"clean"}
    assert {path.name for path in (KIT / "logs").iterdir()} == cases
