# Find adapter errors beyond the first eleven checks

Run these commands in a generated [adapter project](adapters.md) with
a built candidate. Substitute its launch command for `./adapter`. Put all
doctor options before `--candidate`.

```sh
tracebook doctor . --extended --candidate ./adapter
tracebook doctor . --extended --only partial-reduce --only reduce --candidate ./adapter
tracebook run checks/extended/partial-reduce.jsonl --candidate ./adapter
```

By default `doctor` runs 11 cases with 30 input events. Add `--extended`
to run all 21 cases with 61 input events, each in its own fresh process.
Each case stops at its first difference. Repeating `--only` selects a
subset, once per name in manifest order. Optional names need `--extended`.
Use `--json` to inspect paths, discrepancies and unselected cases within
the requested suite. Exit 0 means all selected cases matched, 1 means a
semantic difference and 2 means a setup or operational problem.

## Use a new suite with an older binding

An existing project with all eleven original files can still run the
default suite. Doctor checks the bytes of only the selected traces before
launching your candidate. Missing or edited files stop the run.

Keep the original project as your working directory. With a current
Tracebook installation, generate fresh inputs in a new temporary directory.
All languages share these inputs, so this example can use the Go scaffold
even if your own binding uses another language.

```sh
fresh=$(mktemp -d)
tracebook scaffold go "$fresh/checks-project"
tracebook doctor "$fresh/checks-project" --extended --candidate ./adapter
```

This leaves your binding and edited traces in place. To try a custom trace
directly, pass its path to `tracebook run`.

## Pick a behavior to inspect

| Additional case | What to look for |
| --- | --- |
| `exact-id` | ID 9007199254740993 survives in the book and fill. Owner 37 and fractional prices and sizes stay distinct. |
| `file-priority` | Two asks execute in file order, even though their timestamps and IDs descend. |
| `level-sweep` | Both bids are visible. A sell fills one unit at 101 and two at 99, in that order. |
| `partial-reduce` | The partially filled first bid retains priority when reduced. |
| `partial-reprice` | A price-only change preserves the four units left after a fill. |
| `smaller-replace` | A size-only replacement keeps its price and moves to the back of the queue. |
| `invalid-replace` | A zero price is rejected. Every resting row keeps its position and remaining size. |
| `duplicate-reuse` | An active duplicate fails. Reducing to zero frees the ID for reuse. |
| `absent-cancel` | An unknown cancel fails without creating an empty market. |
| `market-clear` | IDs are scoped by symbol. Clearing ALPHA leaves BETA untouched. |

For example, the [Liquibook public replacement binding](scaffold-cpp.md#reproduce-a-real-queue-difference)
reported this difference after a partial fill.

```text
DIFFERENT  partial-reduce
  After a fill and a reduction, order 1 still leads with two units.
  checks/extended/partial-reduce.jsonl  (--extended --only partial-reduce)
  Event 4  $.state.books[0].bids[0].order_id  candidate resting orders or queue priority differ from the reference
  expected 1  observed 2
```

At event 3, an incoming sell consumes two of order 1's five units. Event 4
reduces its three remaining units by one. The public replacement operation
moves the order behind order 2. Compare the queue immediately after the
reduction, before the next sell can remove either order.

## Observations on unmodified trial bindings

These are local runs of the pinned translations with the default
configuration. Each row uses the first eleven cases for the default column
and the entire suite for the extended column. No process failed to run.

| Binding and pin | Default | Extended | Cases that differed |
| --- | ---: | ---: | --- |
| [nodejs-order-book 11.0.0](../integrations/scaffold_node/README.md) | 10/11 | 19/21 | `reduce`, `partial-reduce` |
| [Liquibook c2bc8e65](scaffold-cpp.md) | 10/11 | 19/21 | `reduce`, `partial-reduce` |
| [PythonMatchingEngine f9415029](scaffold-python.md) | 10/11 | 20/21 | `tick-grid` |
| [Crypton v0.3.11](scaffold-go-trials.md) | 9/11 | 19/21 | `cross-buy`, `cross-replace` |
| [Intrepid v0.26.0](scaffold-go.md) | 11/11 | 21/21 | None |
| [CoralME 1.11.7](scaffold-java.md#reproduce-the-coralme-comparison) | 11/11 | 21/21 | None |
| [gocronx/matcher b8d48356](scaffold-rust.md) | 11/11 | 21/21 | None |
| [orderbook-rs 0.12.0](scaffold-rust.md#compare-two-native-translations) | 11/11 | 21/21 | None |

Each observation covers that binding's visible behavior on these inputs.
A difference could arise in translation or engine policy. Check the
[canonical contract](conformance.md#canonical-semantics) and run a
[profile qualification](conformance.md#profile-qualification) before
making a wider compatibility claim.

## What errors did the checks expose?

The [study](../integrations/starter_coverage/study.py) ran the pinned
Intrepid Go process with one deliberate translation fault at a time. These
are synthetic controls. None of the injected errors is evidence of a
defect in Intrepid.

```text
intrepidkarthi/orderbook v0.26.0  |  One injected fault per run
default   11 cases  30 events   7/27 binding faults detected  2/2 runtime errors detected
extended  21 cases  61 events  26/27 binding faults detected  2/2 runtime errors detected
holdout    6 cases  28 events  27/27 binding faults detected  2/2 runtime errors detected
Extended misses  three-level-cap
Excluded  discard-timestamp, rewrite-rejection-message
These counts apply only to the tested controls. Use --json for every result.
```

One clear gap remains. An adapter hiding all but the first three price
levels on each side passes both starter suites. The
[four-level holdout](../integrations/starter_coverage/holdout/depth.jsonl)
exposes the missing ask at event 4, before the sweep. Try your own deeper
workload, including more orders per level than your snapshot API returns.

The table shows the first case exposing each [injected fault](../integrations/starter_coverage/controls.py)
in manifest order, followed by the holdout cases. Several cases can catch
the same fault. Each of the ten additional cases also has at least one
fault that escapes every *other* starter case.

| First witness | Translation faults detected |
| --- | --- |
| `limit` | `opposite-side`, `missing-owner` |
| `reduce` | `reverse-fills`, `reduce-as-replace` |
| `replace` | `sort-by-source` |
| `reject` | `cancel-missing-applied` |
| `cross-buy` | `incoming-price` |
| `exact-id` | `source-as-owner`, `binary64-id`, `integer-size`, `integer-price`, `fill-id-as-float` |
| `file-priority` | `sort-by-time`, `reverse-buy-fills` |
| `level-sweep` | `best-level-only`, `first-price-for-all` |
| `partial-reduce` | `partial-reduce-as-replace` |
| `partial-reprice` | `replace-from-submitted` |
| `smaller-replace` | `downsize-in-place`, `replace-missing-price-zero` |
| `invalid-replace` | `cancel-before-validation` |
| `duplicate-reuse` | `duplicate-applied`, `retired-id-blocked` |
| `absent-cancel` | `unknown-creates-book` |
| `market-clear` | `global-id`, `clear-all` |
| `depth` | `three-level-cap` |

### How to interpret the counts

The [Go crossing results](scaffold-go-trials.md) motivated checking
execution prices. The [C++ reduction result](scaffold-cpp.md#reproduce-a-real-queue-difference)
motivated distinguishing reduction from replacement before and after a
fill. The remaining probes use [event semantics](event-replay.md) and
[observable fields](conformance.md#what-is-compared), including source
identity, ordered executions and complete queues.

Each input must first pass on the bare process and again through a clean
Python binding around that process. A new session starts for each input
and fault. The wrapper changes a request, a result or the projected queue.
For delegated commands it checks each underlying observation's index,
count and digest against the live snapshot. It recomputes the reported
digest and count from the projected rows. A translation fault scores only
when a semantic comparison finds a difference. Existing disagreements,
identity changes and unexpected operational failures abort the study.
The test suite verifies that the Crypton price discrepancy blocks using
that binding as the clean baseline.

Two malformed results exercise Python binding guards separately. A
duplicate resting row or a rejected command with a fill must fail with
the expected runtime error. Two more controls drop timestamps or change
only rejection message text. They must leave all compared fields intact.
The study cannot detect lost metadata alone. It can detect a change in
FIFO order caused by sorting on that metadata.

The ten additions target observed gaps in this deliberately chosen fault
set. The [six hand-written holdouts](../integrations/starter_coverage/holdout)
use different symbols, prices and histories. They were fixed before the
additional starter cases and share the same known fault families.
These counts cannot estimate detection rates on arbitrary adapters,
combined failures or untested profiles.

### Repeat the study

From a development checkout with Tracebook installed, use Go 1.24 or
newer. The study builds with downloads disabled. If needed, populate the
module cache first using the pinned manifests. The second download is
only needed for the native Crypton tests.

```sh
(cd integrations/intrepid_orderbook && GOWORK=off go mod download)
(cd integrations/scaffold_go/crypton && GOWORK=off go mod download)
python -m integrations.starter_coverage
python -m integrations.starter_coverage --json > study.json
TRACEBOOK_TEST_GO_NATIVE=1 python -m pytest -q tests/test_starter_coverage*.py
```

The JSON includes engine identity, configuration, canonical trace hashes
and the detected and escaped faults for each suite. For each detection,
`evidence[fault][case]` gives the first event, comparison category and
field path. To develop the controls without Go, `--simulate` uses an
in-process reference test double and marks the JSON as simulated.
