# Compare two builds

A baseline rejects a valid buy. The next build accepts the buy and rejects
a valid sell. Both pass one of two cases. The sell is a new regression.

## Reproduce the gate in a checkout

Use Python 3.10–3.13 in a fresh virtual environment. This command is
available on main ahead of the next package release. The example adapter
deliberately rejects one side of the book. It requires no native builds.

```sh
python -m pip install -e .
tracebook-conformance compare examples/revisions/BUY.jsonl examples/revisions/SELL.jsonl \
  --baseline-cmd "python examples/revisions/adapter.py BUY" \
  --candidate-cmd "python examples/revisions/adapter.py SELL" \
  --reduce-trials 10 --output-dir review
```

Expect **exit 1**. Open `review/README.md` for links to both replays, or
[load both JSON files together](replay-comparison.md) from
`review/case-0002/reduced/`. The sell in that directory is sufficient to
reproduce the new rejection. The earlier clear event was removed.

To verify the saved directory, repeat the same command with
`--verify review` in place of `--output-dir review`. The tool reruns
both commands and compares every file byte for byte, including reduced
events, captures, JUnit and the Markdown summary. It checks the file
inventory too. A verified regression still exits 1. A mismatch exits 2.
Supply commands you trust. Nothing in a saved report chooses a program
to execute. This check establishes reproducibility, not authorship.

## Use your own builds

Supply two external adapters implementing the
[conformance protocol](conformance.md). Put any adapter arguments inside
the quoted commands. Each run starts a fresh process with the same input
and reference configuration. The commands are split into arguments and
launched directly. Both executables run locally with your permissions.

```sh
just compare ./baseline ./candidate orders.jsonl --repeat 2 --output-dir local-review
just compare ./baseline ./candidate --suite ./tracebook-suite-v2
just compare ./baseline ./candidate --profile fifo-limit-v1 \
  --seed 42 --count 25 --events-per-trace 200
```

Choose one workload. For files, supply distinct basenames and optional
`--algorithm`, `--tick-size`, `--self-trade-policy` and
`--quantity-decimal-places`. A suite uses the settings of each
hash-checked case. Generate the suite with
`tracebook-conformance sample ./tracebook-suite-v2 --suite-version v2`.
A profile uses the campaign seed schedule and checks every generated
trace, even after a semantic difference. Comparisons do not qualify an
engine for a profile.

Pin the versions reported at startup with `--baseline-version` and
`--candidate-version`. Adapter identity must be stable on each side, but
identical metadata alone cannot distinguish binary files. Keep build
digests and revision pins separately. For a comparison of two captured
qualification workspaces, use [evidence-diff](evidence-diff.md).

## Interpret results in CI

The JSON report goes to stdout. The count summary and diagnostics go to
stderr. Read the per-case rows before interpreting the aggregate counts.

| Status | Baseline and candidate | Default gate |
| --- | --- | --- |
| `pass` | Both reached the end and agreed with the reference | Pass |
| `fixed` | Only the candidate agreed | Pass |
| `regression` | Only the baseline agreed | Fail |
| `same_failure` | Same observed first failure and trigger observation | Pass unless `--strict` |
| `changed_failure` | Both disagreed, with a different first symptom | Fail for review |
| `unmeasured` | At least one run had an operational failure | Error |

Exit 0 means the selected gate passed. Exit 1 flags a semantic change
requiring review. Exit 2 takes precedence on an incomplete comparison.
A launch error, changed adapter identity, unstable repetition or invalid
input can abort the command before any report is written. Set `--repeat`
to check report and failure reproducibility. Repetitions cost two fresh
sessions per case per round. Free-form observation messages are excluded
from semantic equality.

Use a fresh `--output-dir` on Linux or macOS with exclusive directory
renames. The output includes `comparison.json`, `junit.xml`, a linked
review and a numbered folder per input. **Treat the directory as private.**
It contains normalized orders, identifiers and possibly adapter diagnostics.
A viewer capture shows up to eight final observations on each side. If the
windows do not overlap, inspect the files individually or reduce the case.

## How small is the example?

`--reduce-trials N` bounds additional paired deletion attempts per changed
case. Trials retain the direction, triggering source positions, first
difference category, kind, field and values on each side. For final
snapshots the terminal stage replaces the triggering event. The reducer
also retains which field distinguishes two failing builds. The original
positions are one-based. Each result gets one additional paired replay
even if the trial budget is exhausted. `one_minimal` means no further
single deletion preserves that predicate. A shorter input can still
exhibit a related symptom with different values. Unobserved suffixes and
other differences behind the first failure remain unknown.

[See the Go case where the missing fill became an extra ask](../integrations/regression_pairs/README.md#when-both-builds-fail).
