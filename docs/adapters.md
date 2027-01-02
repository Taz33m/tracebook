# Connect your engine

If upgrading an environment with `tracebook-sim` 0.5.x, first run
`python -m pip uninstall -y tracebook-sim` to remove the legacy package.

Pick the smallest check that answers your question. Use a clean Python
3.10–3.13 environment with `python -m pip install "tracebook-conformance==1.2.0"`.

| What you have | First useful result |
| --- | --- |
| [Two book dumps](snapshots.md) | Find an extra level, a different size or the wrong queue position. |
| [A log of incoming commands](recording.md) | Inspect native fields and test your interpretation against known events. |
| A native matching engine | Generate a project below. Submit orders, read back native state and compare every event. |
| [An existing protocol adapter](revisions.md) | Recheck the same inputs before and after a code change. |

## Generate the project

Use a new directory. Tracebook writes source, tests, a language guide and
a `checks` directory. It will not replace an existing destination or start
the generated program.

| Command | Edit | Test inside the new directory |
| --- | --- | --- |
| `tracebook scaffold cpp my-engine` | [engine.hpp](scaffold-cpp.md) | `python test_engine.py` after the build below |
| `tracebook scaffold java my-engine` | [Engine.java](scaffold-java.md) | `java -cp adapter.jar starter.Checks` after building |
| `tracebook scaffold node my-engine` | [engine.mjs](scaffold-node.md) | `node --test checks.test.mjs` with Node.js 24+ |
| `tracebook scaffold python my-engine` | [engine.py](scaffold-python.md) | `python test_engine.py` |
| `tracebook scaffold rust my-engine` | [src/engine.rs](scaffold-rust.md) | `cargo test --locked` |
| `tracebook scaffold go my-engine` | [engine.go](scaffold-go.md) | `go test ./...` |

The tests should fail initially. Start with the smallest order. Connect
submission and the native queue reader, then handle cancellations, reductions,
replacements, clearing and error translation. Keep the matching engine's
decisions visible. For example, a cancellation with resubmission loses
priority and cannot substitute for a priority-preserving reduction.

For Go, run the following commands from the generated directory.

```sh
go build -o adapter .
tracebook doctor . --only limit --candidate ./adapter
tracebook doctor . --candidate ./adapter
```

For JavaScript and TypeScript, run the generated modules directly with
Node.js 24 or newer. Use `bigint` for IDs, tick counts and lots. The
generated code needs no npm packages.

```sh
node --check engine.mjs
node --test checks.test.mjs
tracebook doctor . --candidate node adapter.mjs
```

For Java, use a JDK 17 or newer that matches your Python architecture.
Run the JVM checks after each rebuild. The final command checks the same
JAR through the Python protocol bridge.

```sh
python -m pip install -r requirements.txt
python build.py
java -cp adapter.jar starter.Checks
tracebook doctor . --candidate python adapter.py
```

For C++, install CPython development headers and a C++17 compiler on
Linux or macOS. Run these commands inside the generated directory after
editing the header.

```sh
python -m pip install -r requirements.txt
python build.py
python test_engine.py
tracebook doctor . --candidate python adapter.py
```

For Python use `--candidate python engine.py`. For Rust run
`cargo build --locked` and use `--candidate target/debug/tracebook-adapter`.
All options precede `--candidate`. The command and arguments after it run
with your account's permissions. Review generated and third-party code
before building or executing it.

## Start from observed operations

From the Tracebook repository root run

```sh
work=$(mktemp -d)
tracebook scaffold python "$work/adapter" \
  --from-recording examples/recording/commands.jsonl --operation-field /header/action
```

Open `GETTING_STARTED.md` and `mapping.json`. The seven commands expose five
variants. The generated submission hook points to the first variant. The
meaning of `AMEND` needs review. Reading the absolute size as a decrement
would give priority to the wrong buyer. No raw commands are copied into
the project, though operation labels and field names appear in the draft.
Read the [mapping walkthrough](recording.md) to check the translation
independently. A reviewed mapping translates commands into inputs. It
does not implement a native engine or validate its output.

## Reuse a reviewed mapping

A size of six can mean remove six lots or leave six lots. Choose the
second interpretation for `AMEND` in [this table](../examples/recording/commands.csv).
An independent replay should confirm the choice before you bind the hook.

```sh
work=$(mktemp -d)
d=examples/recording
tracebook scaffold go "$work/checked" \
  --from-recording "$d/commands.csv" --recording-format csv \
  --reviewed-map "$d/reviewed-csv.json" --expected "$d/expected.jsonl"
```

Open `GETTING_STARTED.md` in the new directory. Variant 1 removes lots
with `Reduce`. Variant 2 sets the remaining size with `Replace`. Change that
second rule to a reduction in a copy of the mapping and the command stops
at event 4 before creating the directory.

The project contains the supplied mapping and a `recording-check.json`
receipt with event counts and the canonical trace digest. It leaves out the
commands themselves. The generated translation command uses `--expect-trace`
to withhold the entire replay if the translated bytes change. An unchanged
digest says nothing about changes in ignored columns or engine behavior.
Without `--expected`, only the mapping and translation are checked.

### Try the historical sessions

The [recording trial](recording-trials.md) verifies the input bytes
before exporting a mapping. Run the following from the Tracebook checkout
with `upstream` set to that pinned PythonMatchingEngine checkout.

```sh
work=$(mktemp -d)
python -m integrations.recording_trials "$upstream" --mode mapping --session ana > "$work/ana.json"
tracebook scaffold python "$work/ana" \
  --from-recording "$upstream/data/historic_orders/orders-ana-2019-5-23.csv" \
  --recording-format csv-semicolon --reviewed-map "$work/ana.json"
```

The receipt should count 27,056 commands. It covers incoming orders only.
Use the trial's live mode to compare the native executions.

## Read the diagnosis

Each case starts a fresh process. The 11 checks cover a limit order,
cancellation, reduction, replacement, partial-fill priority, rejection,
clearing, an off-grid price and three crossings at distinct prices.

A buy at 101 crossing a resting ask at 100 should trade at 100 under the
reference policy. [One binding](scaffold-go.md) passed the original eight
cases and returned 101 here. Run `--only cross-buy` to inspect that single
execution. Use `--only cross-sell` and `--only cross-replace` to distinguish
a side-specific difference from a change to an existing order.

The generated inputs must still match the
installed fixtures. To change a trace, edit a copy and use `tracebook run`.
Select specific checks with repeated `--only` arguments. The report names
every check left out. Add `--json` for machine-readable diagnostics.

| Exit | Meaning |
| --- | --- |
| 0 | Every selected check passed. |
| 1 | The engine disagreed with a reference observation. |
| 2 | At least one check could not be measured reliably. |

The [Python example](scaffold-python.md) deliberately reports the engine's
native off-grid price at event 1. That is a contract difference to investigate.
Passing all checks is a reason to try a [larger qualification](conformance.md).
It does not certify a profile.

## When the first 11 checks pass

Run `tracebook doctor . --extended --candidate ./adapter` for ten more
cases. Replace `./adapter` with your usual launch command. One exercises a
partial fill *before* a reduction. Another clears one market while a
second market still has a live order with the same ID.

In the [controlled study](starter-coverage.md), 11 checks caught 7 of 27
injected binding errors. The 21 checks caught 26. A snapshot reader limited
to three price levels still passed. A separate four-level input exposed it.
The numbers describe this control set. They cannot estimate how many
defects remain in your adapter.

## Check the visible book

An adapter can pass the 21 checks and still omit the fourth price.
For a built adapter, run `tracebook probe-depth --candidate ./adapter`.
The [four measurements](adapter-depth.md) separate price depth from order
count at a single price. Each side runs in a fresh process. If an order
vanishes, compare the saved trace with a direct engine read before
attributing the difference to matching behavior.

## What the trials measured

| Engine and pin | Native file lines | Starter checks | Additional evidence |
| --- | ---: | ---: | --- |
| [geseq/orderbook 088c6cfe](../integrations/scaffold_go/geseq/engine.go) | 174 | 11/11 | [Paired with the original 865-line adapter](scaffold-go-adoption.md). Both passed 21 checks and three FIFO profiles, then diverged on precision probes. |
| [nodejs-order-book 11.0.0](../integrations/scaffold_node/engine.mjs) | 80 | 10/11 | [Five native journal entries](scaffold-node.md) replayed with an ID above 2⁵³. A quantity reduction changed priority. |
| [CoralME 1.11.7](../integrations/scaffold_java/Engine.java) | 135 | 11/11 | [Two fresh JARs](scaffold-java.md#results-and-boundaries) matched 5,000 events each. The binding checks zero ticks and excessive cancellation before calling the engine. |
| [Liquibook c2bc8e65](../integrations/scaffold_cpp/liquibook.hpp) | 129 | 10/11 | [Three-event sequence](scaffold-cpp.md#reproduce-a-real-queue-difference) shows a partial reduction moving the first bid behind the second. |
| [PythonMatchingEngine f9415029](../integrations/scaffold_python/engine.py) | 133 | 10/11 | 13 compatible events matched. The tick grid differed. |
| [gocronx/matcher b8d48356](../integrations/scaffold_rust/engine.rs) | 122 | 11/11 | Two offline builds matched 5,000 generated limit events each. |
| [orderbook-rs 0.12.0](../integrations/scaffold_rust/orderbook.rs) | 163 | 11/11 | Zero ticks required an explicit precheck. [Inspect the tradeoff](scaffold-rust.md#compare-two-native-translations). |
| [intrepidkarthi/orderbook v0.26.0](../integrations/scaffold_go/engine.go) | 112 | 11/11 | 15,000 generated events across three FIFO profiles matched. An unfillable FOK disagreed. |
| [Crypton v0.3.11](../integrations/scaffold_go/crypton/engine.go) | 170 | 9/11 | [A buy crossing a cheaper ask](scaffold-go-trials.md) traded at a different price. |

Counts include comments and blanks in the formatted translation file and
exclude generated helpers, separate test files and dependency manifests.
The two Go trials also use a [shared FIFO helper](scaffold-go-trials.md).
The orderbook-rs file includes its inline boundary test. The Rust helper
reads the active queue for reductions and stages replacements on a copy. These are
agent-authored bindings for known, pinned engines. The profiles differ.
The trials measure code required in these integrations. Independent
maintainer effort and time to first comparison remain unmeasured.
