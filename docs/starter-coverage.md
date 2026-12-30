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
