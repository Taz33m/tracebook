# When a smaller failure loses the regression

[Eight orders](masked.jsonl) · [Two-order reproducer](reduced.jsonl) · [Paired report](proof.json) · [All 60 runs](results.csv)

A seller offers nine units at 99. The same account submits a fill-or-kill buy for
six at 99. With `CANCEL_RESTING`, none of those nine units are eligible to
fill the buy. The buy should leave the book untouched. In the affected Rust
build, the sell order disappears.

The eight-event input also contains another queue at 100. Removing the first
four events lets an earlier buy hit that queue. Both builds then disagree with
Tracebook over which makers should remain. A reducer preserving only the
book-state failure class can stop there and discard the fill-or-kill order.

| Input | Order IDs kept | Parent | Fix |
| --- | --- | --- | --- |
| Original | 10, 11, 12, 1, 2, 3, 4, 5 | Differs | Passes |
| Default reduction | 2, 3, 4 | Differs | Differs |
| With `--control-cmd` | 1, 5 | Differs | Passes |

The paired run rejected two trials that also failed on the fix. It ran the
parent 13 times and the fix seven times. Both builds use the same adapter.

## What the benchmark measures

We selected four documented upstream changes in two engines. Each run checks
the commit immediately before the change and the fixing commit against the
same Tracebook reference. The inputs are synthetic reconstructions built
from upstream reports. Both taker sides and quantity multipliers 1, 2 and 5
give six variations of each of ten configurations. Three additional
orders away from the touch give the reducer context to discard.

| Upstream change | Cases | Parent differs, fix passes | Both differ | Both pass |
| --- | ---: | ---: | ---: | ---: |
| [Go pro-rata handling of own orders](https://github.com/intrepidkarthi/orderbook/commit/ce1d453c6fdfdaf8a730bb2905d7495b89cb5067) | 30 | 18 | 6 | 6 |
| [Rust fill-or-kill eligibility](https://github.com/joaquinbejar/OrderBook-rs/commit/25a2ce7fbcd44bebeae6a503b23221b018422438) | 12 | 12 | 0 | 0 |
| [Rust self-cross residual](https://github.com/joaquinbejar/OrderBook-rs/commit/f5ea5ee2fa5e77e18c530649b1bbffcb27950b6d) | 6 | 6 | 0 | 0 |
| [Rust unreachable maker](https://github.com/joaquinbejar/OrderBook-rs/commit/7b45d670dd114662dee0cc0236d7921bec2d6c3e) | 12 | 0 | 6 | 6 |
| **Total** | **60** | **36** | **12** | **12** |

On the 36 separating inputs, a fresh replay of the default reductions
retained the contrast in **30/36**. Paired reduction retained it in **36/36**
with 234 candidate runs and 102 control runs, excluding verification.
All six gains come from the same masking pattern. These counts describe
this suite only. They do not estimate detection rates in other engines.

### Why 24 cases are excluded from reduction

- **Six negative controls.** The Go maker and taker have different owners.
  Both versions agree with Tracebook.
- **Six allocation differences.** Two eligible orders split an uneven
  pro-rata fill. The Go adapter uses six decimal places internally. For the
  base case, the fixed build gives the first maker 1.071429 units and
  Tracebook expects 1.071428571429. Both revisions differ from the reference.
- **Six policy differences.** Under `CANCEL_RESTING`, both Rust builds
  remove an own order behind enough foreign liquidity to fill the taker.
  Tracebook keeps that order. This policy differs from the one changed by
  the upstream fix.
- **Six blind spots.** Under `CANCEL_INCOMING`, both Rust builds produce
  the same observed fills and resting state when the taker finishes before
  reaching its own order. The adapter maps a native self-trade prevention
  result to `applied`. The normalized observations cannot distinguish the
  terminal cancellation reason from a successful fill in these cases.

### What minimal means

The harness separately replays both builds after each of **84 single-event
deletions**. Zero deletions preserve the original divergence category and
the contrast. Six deletions in `fok-partial` still distinguish the builds
by book state instead of trades. The CSV records these in `changed_category`.
A one-minimal example is relative to the predicate. A different predicate
can produce a shorter witness. Even a passing control cannot prove the
root cause of a failure.

## Reproduce

Use a fresh Python 3.10–3.13 environment in the repository root, Git, Bash,
Go 1.26.5, rustup and a native linker. The build fetches and compiles eight
upstream revisions from [the pins](revisions.txt). No upstream code is
vendored. The two Rust locks pin pricelevel 0.8.0 and 0.9.1 respectively.
The older adapter uses the pre-namespace clock constructor and lacks the
new duplicate-ID error variant. All inputs use unique IDs.

```sh
python3 -m pip install -e .
rustup toolchain install 1.100.0 --profile minimal
d=integrations/regression_pairs
work=$(mktemp -d)
"$d/build.sh" "$work/engines"
python3 "$d/benchmark.py" "$work/engines" --traces "$work/inputs" > "$work/results.csv"
diff -u "$d/results.csv" "$work/results.csv"

tracebook-conformance minimize "$d/masked.jsonl" \
  --self-trade-policy CANCEL_RESTING \
  --control-cmd "$work/engines/25a2ce7fbcd44bebeae6a503b23221b018422438" \
  --events-output "$work/reduced.jsonl" --output "$work/proof.json" \
  --candidate "$work/engines/111def110fde5eee5c756463f7546e3e22fb4f8f"
cmp "$d/reduced.jsonl" "$work/reduced.jsonl"
```

For the automated check, also install [Just](https://just.systems/) (CI uses 1.59.0).
Run `just regressions` to perform the entire check
in a temporary directory, including a diff of the full report. Use
`just regressions-check "$work/engines"` to reuse the compiled binaries.
CI installs and runs this check from the source archive outside the checkout.
The proof records the reference version. A release version change requires
reviewing and regenerating that report.

The CSV identifies the fixing commit by its first 12 hex digits. Blank
reduction fields mean that the input did not separate the builds. The
harness aborts on adapter errors, revision mismatches, failed replays or
a deletion that still separates the builds with the original category.

## Proposals from an agent

[Checks](agent_proposals.py) · [Connect to agent](../../docs/connect-agent.md#bring-two-builds)

`tracebook agent verify --run-native` decides whether new orders fail on the
older build with the supplied symptom and pass on the newer one. `just regressions-check` runs five hand-written
proposals on the pinned Rust and Go revisions. Two must be verified. Two must
be refused because the older build passes them, and one because the newer
build also differs from the reference. They test the verifier. They do not
measure how well an agent proposes.

## When both builds fail

[Six events](changed-go.jsonl) · [Workload](transitions.py) · [All four comparisons](transitions.json)

In the Go pair, one account offers five units at 99 and four at 100.
Another account offers nine at 100, ahead of that second order. The first
account then buys three at 100 under `CANCEL_RESTING`.

Under Tracebook’s pro-rata rules, both of the buyer’s own asks are
removed before the allocation at 100. The trade takes three of the nine
units from the other account, leaving one ask for six units. The older
build reports zero trades where the reference reports one. The later
build reports the trade and ends with two asks. Both fail at the same
event. A pass count misses the change. These are differences relative
to Tracebook's contract, not claims about intended venue policy.

From a checkout with the tools above, build once and replay the case.

```sh
work=$(mktemp -d)
integrations/regression_pairs/build.sh "$work/engines"
just changed-example "$work/engines" "$work/go"
```

The recipe checks both version pins, runs each build twice, and rebuilds
the saved directory independently. It expects the comparison to exit 1.
The four-event reduction removes a buy and its cancellation. Open the
two JSON captures under `go/case-0001/reduced/` in the replay viewer.

### How often did the first failure change?

| Pair by fixing revision | Both pass | Fixed | Same first failure | Changed failure | New failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Go ce1d453c | 24 | 128 | 36 | 4 | 0 |
| Rust 25a2ce7f | 426 | 69 | 81 | 0 | 0 |
| Rust f5ea5ee2 | 495 | 27 | 54 | 0 | 0 |
| Rust 7b45d670 | 522 | 0 | 54 | 0 | 0 |
| Total | 1,467 | 224 | 225 | 4 | 0 |

The 192 synthetic combinations vary four ownership patterns, three price
layouts, eight buy quantities and two self-trade policies. Go uses only
limit orders. Each Rust pair also runs IOC and FOK, for 576 cases per
pair. All 1,920 cases completed. The hashes cover the ordered inputs,
configurations, outcomes and first observed symptoms. These related
cases are not independent defect counts. Later differences behind an
earlier failure remain unknown. `just regressions-check "$work/engines"`
compares the complete results and checks both historical reproducers.

### What a file-only comparison can see

[Per-build results](export-coverage.json) · [Reproduction](export_coverage.py)

Each revision above contributes one run per input. Of 3,840 runs, 682
disagreed with the reference on a state, execution or rejection. On the
same runs the file comparison exposed the following differences.

| Evidence available | Differences found | Missed |
| --- | ---: | ---: |
| Final quantity at each price | 652 | 30 |
| Final queue with IDs and quantities | 682 | 0 |
| Final quantity at each price and ordered fills | 682 | 0 |

All 30 depth misses occurred on the Go pair. The script checks the price
totals with independent decimal addition, the queues against native
snapshots and the flattened fills against per-event trades. The counts
are specific to this grid of related inputs. An execution can empty
both books in the wrong order, and a rejection can change neither
resting orders nor fills. No final snapshot proves lifecycle conformance.

Run `just regressions-check "$work/engines"` with the eight pinned
binaries above to regenerate the table and check it against the archive.
