<p align="center">
  <img src="https://raw.githubusercontent.com/Taz33m/tracebook/main/docs/logo.png" alt="Tracebook logo: an open book of order-book rows, with one row out of line" width="150" />
</p>

<h1 align="center">Tracebook</h1>

<p align="center">
  <strong>Conformance testing and reproducible failure analysis for matching engines.</strong>
</p>

<p align="center">
  <a href="https://github.com/Taz33m/tracebook/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Taz33m/tracebook/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://pypi.org/project/tracebook-conformance/"><img alt="PyPI" src="https://img.shields.io/pypi/v/tracebook-conformance?label=PyPI" /></a>
  <a href="https://pypi.org/project/tracebook-conformance/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/tracebook-conformance" /></a>
  <a href="https://github.com/Taz33m/tracebook/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green" /></a>
</p>

Tracebook runs the same normalized order-lifecycle trace against an inspectable
reference engine and your Rust, C++, Java, Python, or other candidate. It stops
at the first semantic difference, explains what drifted, and reduces the
failure to a deterministic JSONL reproducer.

### A filled order that still trades

Run a real regression from a fresh Python 3.10–3.13 environment. The wheel
contains the recordings. The demo runs offline with no compiler or checkout.

If upgrading an environment with `tracebook-sim` 0.5.x, first run
`python -m pip uninstall -y tracebook-sim` to remove the legacy package.

```sh
python -m pip install "tracebook-conformance==1.1.0"
tracebook demo
```

An iceberg buy returned `FILLED`, but one lot still rested. A second seller
traded against the same ID. The demo checks this [native evidence](docs/order-state.md),
compares it with a local patch and checks maker histories from Go and Node.
Use `tracebook demo --json` for machine-readable reports. Exit 0 means the
expected findings reproduced, including the original failure.

### Connect to agent

Give an agent one case and ask for an additional regression. Tracebook
checks the returned findings and runs the proposed quantities against
two pinned originals and their corrected controls.

```sh
python -m pip install "tracebook-conformance[agent]==1.1.0"
tracebook agent connect --launch codex
# After Codex saves reply.json, run with Go 1.24+
tracebook agent verify reply.json --run-native --output receipt.json
```

Use `tracebook agent connect --format html --output case.html` for a local
panel or `tracebook agent export --output case.json` for a portable task.
Both work with the base install. By default the public iceberg case is
selected. Custom recordings support explanation and comparison.
[Connect a client and install the skill](docs/connect-agent.md).

### Same fills. Wrong order.

Both engines traded 69 units at the same price and ended with empty books.
Only one respected the queue. After a partial fill, the older buyer still
had 55 units ahead of the newer buyer’s 14. The affected engine filled the
14 first.

[**Step through the four events ↗**](https://taz33m.github.io/tracebook/) ·
[Affected run](docs/case-studies/issue-88/affected.md) ·
[Fixed run](docs/case-studies/issue-88/fixed.md)

[![Two crossing lines show the 55-unit fill and 14-unit fill changing places between engines](docs/replay.png)](https://taz33m.github.io/tracebook/)

Flash discovered this defect in `orderbook-rs`. Tracebook reduced the
15,739-event prefix to four inputs. Switch from **Affected** to **Fixed**
at event 4 to compare the recorded Rust runs.

[Quick start](#quick-start) · [Paired reduction](#keep-the-regression-when-shrinking-a-trace) · [Real failure](#a-real-four-event-rust-failure) ·
[Profiles](#portable-semantic-profiles) · [Qualification](#profile-qualification) · [Adapters](#engine-adapters) ·
[CI](#continuous-integration) · [Architecture](#architecture) · [Research](#research-and-citation)

## What did three Go engines agree on?

All three bindings passed four queue checks. Intrepid and Geseq matched
all 75 generated traces. Crypton passed 19 of 21 starter checks, yet
every generated trace encountered a difference under the maker-price rule.
[Compare the engines and reproduce the results](docs/engine-comparison.md).

A separate [two-order native test](docs/case-studies/iceberg-status.md)
found an iceberg buy reported as `FILLED` with a lot still on the book.
A third seller traded that lot. The test runs on two pinned Intrepid
revisions and checks a local correction to both.

Check each recording separately. The original exits 1 with three inconsistent
results. The local control exits 0 for the same five cases.

```sh
tracebook demo --sample affected | tracebook check-state -
tracebook demo --sample control | tracebook check-state -
```

## Compare two exports without an adapter

Order 3 should have been removed. The Go engine left four extra units
on the ask at 100. Try the two files from this repository in a clean
Python 3.10–3.13 environment.

```sh
python -m pip install "tracebook-conformance==1.1.0"
d=examples/snapshots
tracebook diff "$d/expected.json" "$d/native.csv" --actual-map "$d/columns.json"
```

```text
Different across 1 price level
X ASK @ 100
  expected 6, orders 1
  actual   10, orders 2
  unexpected order 3
Checked  depth, orders
Unchecked  priority, owners, fills, outcomes, intermediate_state
```

Exit 1 means a difference was found. [Compare your own CSV or JSON
exports](docs/snapshots.md), generate a baseline from a trace, or add
ordered fills to catch priority errors when the final books agree.

**What if the totals agree at every step?** In a
[four-event Go example](docs/snapshots-series.md), two orders split a fill
differently. Comparing their remaining sizes catches it at event 3.
Sampling events 2 and 4 misses it.

[**Try orders vs totals ↗**](https://taz33m.github.io/tracebook/checkpoints.html) ·
[View the printed comparison](https://taz33m.github.io/tracebook/pro-rata.html)

Add `--html comparison.html` to the diff command to save your own
[offline report](docs/snapshots.md#save-a-comparison-for-review) in a new file.

## Connect your engine

Choose your language, then generate a project in a new directory.

[Python](docs/scaffold-python.md) · [Go](docs/scaffold-go.md) ·
[Rust](docs/scaffold-rust.md) · [C++](docs/scaffold-cpp.md) ·
[Java](docs/scaffold-java.md) · [JavaScript and TypeScript](docs/scaffold-node.md)

```sh
tracebook scaffold go my-engine
cd my-engine
go build -o adapter .
tracebook doctor . --only limit --candidate ./adapter
```

The project builds with working protocol framing. Its first test identifies
the missing engine translation.

**How much code do you write?** The original adapter for
[geseq/orderbook](docs/scaffold-go-adoption.md) took 865 Go lines.
With the starter, the engine-specific file took **174 lines**.
Tracebook generated 1,186 more runtime lines. Both bindings passed the
same 21 checks and three 5,000-event FIFO campaigns. Three precision
tests outside those campaigns showed where the translations disagree.

The [Rust examples](docs/scaffold-rust.md#compare-two-native-translations)
used 122 and 163 lines of translation.
[Compare all nine bindings](docs/adapters.md#what-the-trials-measured).

[**Run the 11 adapter checks**](docs/adapters.md) ·
[Try the 21-case suite](docs/starter-coverage.md) ·
[Probe visible depth](docs/adapter-depth.md) ·
[Start from a native command log](docs/recording.md)

In [two historical sessions](docs/recording-trials.md), Tracebook matched
the native engine’s 302,176 incoming commands and 13,808 ordered fills.
Both sessions ended empty. The trial checks commands and executions.
A [separate check at event 2,048](docs/recording-reconciliation.md)
matched 82 resting orders and caught two same-price bids swapped in the
export. The session left owner IDs untested.

## Compare two builds

Two historical Go builds both fail at event six. The earlier one reports
**no fill**. The later one fills all three units but leaves **two asks instead
of one**. Tracebook reduces the case to four orders while preserving both
differences. [Inspect the inputs and benchmark](integrations/regression_pairs/README.md#when-both-builds-fail).

| Start with | What to run |
| --- | --- |
| Two adapters and your orders | [Check which cases changed](docs/revisions.md) |
| Two saved replay captures | [Compare them in the browser](docs/replay-comparison.md) |
| Two qualification workspaces | [Verify the evidence and compare coverage](docs/evidence-diff.md) |
| A market-data book mirror | [Reproduce a queue or fill discrepancy](docs/book-replay-conformance.md#walkthrough-with-two-probe-bugs-and-a-fix) |

## Replay your own run

From a checkout, create a fresh environment with Python 3.10–3.13. The viewer export
is included in the conformance wheel.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
tracebook-conformance run integrations/orderbook_rs/regressions/flash-issue-88-reduced.jsonl \
  --tick-size 1 --quantity-decimal-places 0 --replay-output replay.json \
  --candidate python3 examples/conformance_adapter.py
```

Choose **Open replay** in the [viewer](https://taz33m.github.io/tracebook/)
and select `replay.json`. Use the arrow keys to step through the last eight
comparisons. Replace the input and candidate above to inspect your own run.
The viewer reads captures up to 5 MB locally and displays the recorded
verdict. It does not execute adapters or verify the file’s authenticity.
Review event and adapter data before sharing. For offline use, serve
`python3 -m http.server 8000 --bind 127.0.0.1 --directory viewer` and
open [localhost](http://127.0.0.1:8000/).

## Quick Start

Tracebook requires Python 3.10-3.13. Install the dependency-light conformance
distribution and materialize the current hash-verified adversarial suite:

```bash
python -m pip install "tracebook-conformance==1.1.0"
tracebook-conformance sample ./tracebook-suite-v2 --suite-version v2
tracebook-conformance --help
```

Suite v2 is the current default; the explicit option makes the copied contract
unambiguous if a later release adds another suite. These commands do not
require a source checkout, NumPy, or psutil. Install
`tracebook-sim==1.1.0` instead when you need the simulator, benchmark,
profiling, visualization, replay, or corpus commands. Users migrating that
distribution from 0.5.x must use the uninstall-first handoff above:

```bash
python -m pip install "tracebook-sim==1.1.0"
```

The
[package-boundary decision](https://github.com/Taz33m/tracebook/blob/main/packaging/lightweight-conformance.md)
documents the one-time ownership handoff and recovery command. A candidate
engine remains a separate process by design. Once it speaks the
[versioned NDJSON protocol](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md),
run a deterministic campaign:

```bash
tracebook-conformance campaign \
  --profile fifo-limit-v1 \
  --seed 42 \
  --traces 25 \
  --events-per-trace 200 \
  --candidate-cmd './matching-engine --tracebook-stdio' \
  --corpus-dir .tracebook/corpus \
  --stop-after-first \
  --junit-output .tracebook/conformance.xml
```

Exit code `0` means every requested trace conformed. Exit code `1` means a
semantic difference was preserved with the original failure, reduced
reproducer, semantic diff, coverage evidence, campaign metadata, and JUnit
result. Exit code `2` is reserved for an invalid configuration, adapter
protocol, process, or filesystem failure.

For a new integration, [generate an adapter project](docs/adapters.md).
For a maintained adapter, use the
[native orderbook-rs walkthrough](https://github.com/Taz33m/tracebook/tree/main/integrations/orderbook_rs)
or the small
[Python process example](https://github.com/Taz33m/tracebook/blob/main/examples/conformance_adapter.py).
The Python example demonstrates protocol framing around Tracebook's own
reference adapter; it is not an estimate of real engine-integration effort.
Native integrations must faithfully translate lifecycle operations, numeric
representations, ordered snapshots, and source IDs. The frozen
[design-partner study](https://github.com/Taz33m/tracebook/blob/main/docs/qualification-design-partners.md)
records adapter files ranging from 672 to 1,056 Rust lines and an 865-line Go
adapter plus 130 lines of tests.
Engine maintainers and independent evaluators can also open a structured
[engine qualification report](https://github.com/Taz33m/tracebook/issues/new?template=engine_qualification.yml).
Successful and blocked attempts are both useful: the report records time to
evidence, adapter size, protocol questions, profile boundaries, and whether the
result belongs in the candidate project's CI.

## A Real Four-Event Rust Failure

[Flash's matching-engine benchmark](https://github.com/flash1-dev/matching-engine-benchmark)
reported a historical FIFO defect in an `orderbook-rs` dependency: after a
partial fill, the oldest maker's remainder moved behind a later maker at the
same price. Upstream tracked the defect as
[`orderbook-rs` #88](https://github.com/joaquinbejar/OrderBook-rs/issues/88)
and fixed it in
[`PR #131`](https://github.com/joaquinbejar/OrderBook-rs/pull/131).

Flash's merged schema-v1 export localizes its canonical stream at sequence
`15738`. Tracebook converts the exact 15,739-message prefix and reduces it to
four actual workload events. Independently, seed `42` generates a portable
Tracebook probe whose first incorrect trade is event `173`; that trace also
reduces to four events while preserving the same maker-priority defect.

<p align="center">
  <img src="https://raw.githubusercontent.com/Taz33m/tracebook/main/docs/assets/failure-proof.png" alt="Tracebook finds queue-priority drift at event 173 and reduces it to four events" width="860" />
</p>

With the 1.1.0 wheel installed, rustup with Rust 1.88.0, a native linker, and
access to the pinned Cargo dependencies, run this in an empty directory:

```bash
tracebook-conformance fifo-proof
```

It rebuilds both candidates, minimizes the full Flash prefix in 19 of the
default 100 runs, and writes the verified four events to `fifo-proof.jsonl`. On the final sell, FIFO requires
maker `146075`. The affected engine fills maker `185199` first.

The reduced trace then becomes an ordinary CI regression: it must reproduce
against the affected revision and pass against `orderbook-rs` `0.12.0`.

- [Read the provenance and reduction case study](https://github.com/Taz33m/tracebook/blob/main/docs/case-studies/orderbook-rs-issue-88.md)
- [Inspect the Flash schema-v1 divergence](https://github.com/Taz33m/tracebook/blob/main/integrations/flash_benchmark/artifacts/orderbook-rs-issue-88-divergence.json)
- [Inspect the Flash-derived four-event regression](https://github.com/Taz33m/tracebook/blob/main/integrations/orderbook_rs/regressions/flash-issue-88-reduced.jsonl)
- [Inspect the four-event JSONL reproducer](https://github.com/Taz33m/tracebook/blob/main/integrations/orderbook_rs/regressions/issue-88-reduced.jsonl)
- [Review the native Rust adapter](https://github.com/Taz33m/tracebook/tree/main/integrations/orderbook_rs/src)

This is a retrospective import of a defect Flash discovered, not a Tracebook
discovery claim. The value Tracebook adds is deterministic generation,
first-divergence localization, minimization, replay, and a reusable regression
artifact.

## Keep the regression when shrinking a trace

An [eight-order case](integrations/regression_pairs/masked.jsonl) fails on
one Rust revision and passes after the fix. The default reducer can shrink
it to a different, three-order disagreement that fails **on both builds**.
Give Tracebook the passing build as a control and it keeps the two orders
that expose the regression.

```sh
tracebook-conformance minimize events.jsonl --self-trade-policy CANCEL_RESTING \
  --control-cmd ./fixed-adapter --events-output reduced.jsonl \
  --output proof.json --candidate ./affected-adapter
```

To export a review directory in one step, use a checkout of `v1.1.0` with
both adapter commands locally available.

```sh
just investigate events.jsonl ./affected-adapter ./fixed-adapter review --self-trade-policy CANCEL_RESTING
```

Open `review/candidate.json` and `review/control.json` in the
[viewer](https://taz33m.github.io/tracebook/) or read the Markdown reports
offline. The command repeats the reduction and checks both captures before
writing the directory. It includes a copy of the original input. Keep it
private when working with sensitive traces. [Verification details](docs/conformance.md#compare-against-a-passing-control).

Across 60 synthetic cases on
four historical changes, 36 separated the builds. Default reduction kept
30 of those contrasts. Paired reduction kept all 36. The six gains are
variations of a single failure pattern.

[Reproduce the benchmark](integrations/regression_pairs/README.md) ·
[Inspect the paired proof](integrations/regression_pairs/proof.json) ·
[View every result](integrations/regression_pairs/results.csv)

## What It Compares

| Surface | Comparison |
| --- | --- |
| Outcomes | Applied or rejected status plus stable rejection reason |
| Trades | Ordered maker/taker source IDs, side, price, and quantity |
| Resting state | Full price-time queue order, remaining quantity, owner, and symbol |
| Lifecycle | New, cancel, reduce, replace, clear, duplicate, and inactive requests |
| Instructions | Limit, market, IOC, FOK, and configured self-trade prevention |
| Isolation | Independent multi-symbol books and canonical state hashes |
| Evidence | Candidate-independent semantic coverage for compared events |

Tracebook transfers compact observations after each event and requests a full
queue snapshot only at divergence and completion. Candidate execution time is
not presented as engine latency because it includes process, serialization, and
adapter overhead.

## Portable Semantic Profiles

Profiles are versioned contracts. Existing names do not silently acquire new
behavior, so seeds and campaign hashes remain reproducible.

| Profile | Contract |
| --- | --- |
| `fifo-limit-v1` | FIFO limit orders, partial fills, cancel, reduce, replace, clear, duplicates, inactive requests, and multiple symbols |
| `fifo-decimal-v1` | `fifo-limit-v1` with two-decimal quantities from 0.01 to 20,000.00 |
| `fifo-full-v1` | `fifo-limit-v1` plus market, IOC, and FOK instructions |
| `fifo-partial-fill-v1` | Portable FIFO lifecycle plus the real partial-fill continuation probe |
| Bundled suite v2 (current default) | Nine adversarial fixtures covering FIFO, instructions, encounter-based STP, tick grids, deep cancellation, multiple symbols, and pro-rata |

Campaigns use specified SplitMix64 trace seeds and candidate-independent
generation. Immutable suite v1 remains available explicitly for reproducing its
original eight-case contract. Reports distinguish semantic workload coverage
from Python source coverage.

[Read the profile, protocol, hashing, and minimizer contracts](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md).

## Profile Qualification

Use one command for the fixed and generated evidence inside the contract your
engine actually claims:

```bash
tracebook-conformance qualify \
  --profile fifo-limit-v1 \
  --seed 42 \
  --traces 25 \
  --events-per-trace 200 \
  --candidate-cmd './matching-engine --tracebook-stdio' \
  --output-dir .tracebook/qualification
```

The atomic bundle includes `qualification.json`, `qualification.xml`, selected
fixed-suite results, campaign results, semantic coverage, and any minimized
failure. Qualification selection contract v1 uses bundled suite v2 by default;
these are separate version boundaries. `fifo-limit-v1` qualification does not
run STP or pro-rata cases, so unsupported features stay explicit without
becoming false failures.

With the 1.1.0 conformance wheel installed, `tracebook-conformance qualify-pair` takes the
adapter and a pinned Git commit, builds two independent captures, and verifies
the resulting FIFO evidence. [Run the Go example or bring your adapter](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#captured-two-run-evidence).

The 1.1.0 wheel includes the captured evidence commands. Record the wheel
hash and candidate revision with the two qualification reports.

For release evidence, do not rely on one successful workspace. Start a captured
pair with `tracebook-conformance evidence-init`, run the canonical qualification
once in each generated clean root with the plan's pinned candidate name,
revision, and snapshot, then run `tracebook-conformance evidence-verify`. The
verifier emits a compact `evidence-manifest.json` only when both source trees
remain unchanged and both qualification bundles agree on terminal result,
candidate metadata, deterministic IDs, counts, coverage, and every artifact
byte. See the [captured evidence workflow](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#captured-two-run-evidence).

[Read the research-grounded roadmap and adoption experiment](https://github.com/Taz33m/tracebook/blob/main/docs/research-roadmap.md).

## Architecture

```mermaid
flowchart LR
    G["Versioned campaign"] --> R["Runner"]
    T["Normalized trace"] --> R
    R --> O["Reference engine"]
    R --> A["NDJSON adapter"]
    A <--> E["Candidate engine"]
    O --> D["Semantic diff"]
    A --> D
    D --> P["JSON / JUnit"]
    D --> M["Minimizer"] --> B["Failure bundle"]
```

The process boundary keeps the candidate independent of Tracebook's Python
implementation. Adapters translate only between native engine operations and
the canonical protocol.

[Open the detailed component map](https://github.com/Taz33m/tracebook/blob/main/docs/architecture.md).

## Engine Adapters

| Candidate | Native surface | Evidence |
| --- | --- | --- |
| [`intrepidkarthi/orderbook` v0.26.0](https://github.com/Taz33m/tracebook/tree/main/integrations/intrepid_orderbook) | Go submitted-order CLOB using native process, cancel, reduce, replace, FIFO/pro-rata, STP, trades, and resting-order inspection | `fifo-limit-v1`, `fifo-partial-fill-v1` and `fifo-decimal-v1` each pass 3/3 fixed cases, 25/25 generated traces, 5,000 events, and 10/10 capabilities; one native unfillable-FOK rejection is retained as the explicit `fifo-full-v1` contract difference |
| [`orderbook-rs` 0.12.0](https://github.com/Taz33m/tracebook/tree/main/integrations/orderbook_rs) | Rust FIFO lifecycle, market/IOC/FOK, STP, deterministic trade IDs, consumption-order queue snapshots | Conformant generated FIFO campaign; `fifo-limit-v1` and `fifo-decimal-v1` qualify; `7/9` standard cases with pro-rata and one STP policy difference explicit; semantics reviewed in upstream [issue #203](https://github.com/joaquinbejar/OrderBook-rs/issues/203) and Tracebook [issue #57](https://github.com/Taz33m/tracebook/issues/57) |
| [`gocronx/matcher` 0.2.0](https://github.com/Taz33m/tracebook/tree/main/integrations/gocronx_matcher) | Pinned Rust FIFO limit lifecycle over native events and snapshot format v1 | `fifo-limit-v1` and `fifo-decimal-v1` each pass 3/3 fixed cases, 25/25 generated traces, and 10/10 capabilities; upstream observation and replacement questions remain explicitly pending in [issue #7](https://github.com/gocronx/matcher/issues/7) |
| Historical `orderbook-rs` issue #88 | Exact affected Rust dependency behind an opt-in Cargo feature | Flash sequence `15738` and generated event `173` independently reduce to four-event regressions |
| `faulty-orderbook-adapter` | Real Rust engine plus one documented injected queue-priority fault | Synthetic negative control reduced from event `173` to five causal events |
| [PythonMatchingEngine](https://github.com/Taz33m/tracebook/tree/main/integrations/python_matching_engine) | Pinned FIFO limit lifecycle, cancellation, reduction, replacement, clear, and queue snapshots | Compatible trace passes; unsupported instructions, STP, tick grid, and pro-rata remain visible differences |
| Your engine | Any language that can read and write newline-delimited JSON | Start from the [adapter contract](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md) and gate only the profile your engine claims |

A divergence means two configured contracts disagree. It does not, by itself,
declare either project incorrect.

Order-book mirrors are tested on a deliberately different surface. The pinned
[`NautilusTrader` L3 integration](https://github.com/Taz33m/tracebook/tree/main/integrations/nautilus_trader)
passes `l3-book-replay-v1`, which exercises native deltas, queue snapshots, and
non-mutating simulated fills. That result is not matching-engine conformance;
see the [book-replay contract](https://github.com/Taz33m/tracebook/blob/main/docs/book-replay-conformance.md).

## Failure Artifacts

Every stopped campaign writes an atomic, content-addressed bundle:

| Artifact | Purpose |
| --- | --- |
| `campaign.json` | Seed, profile, generator version, trace count, campaign hash, and coverage |
| `failure.json` | Failure class, exact semantic path, engines, IDs, and reproduction expectation |
| `original.jsonl` | Complete generated history through the first divergence |
| `reduced.jsonl` | Deterministic minimized reproducer |
| `minimization.json` | Run budget, reduction evidence, and one-minimal status |
| JUnit XML | Portable test-report projection; the sample workflow uploads it, and a separate CI reporter is required for pull-request annotations |

Replay a stored expectation without regenerating anything:

```bash
tracebook-conformance reproduce \
  .tracebook/corpus/<failure-id>/reduced.jsonl \
  --candidate-cmd './matching-engine --tracebook-stdio'
```

## Continuous Integration

For Tracebook development, activate a [development environment](CONTRIBUTING.md)
and run `just ci`. Actions uses that recipe on Python 3.10–3.13. Additional
recipes cover the clean package installation (`just check-packages`)
and browser interactions (`just viewer`). On eight pinned builds,
`just regressions` runs 1,920 revision comparisons and a separate 60-case
benchmark. Of those 60 cases, 36 distinguish the builds and enter reduction.

### Check your own engine

This minimal job installs the public PyPI release. It assumes that a faithful
stdio adapter already exists and can be built in the candidate repository; the
adapter is the substantive engine-specific integration work. Replace the
placeholder build and candidate commands:

```yaml
name: Matching engine conformance

on: [pull_request]

jobs:
  conformance:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v6
        with:
          python-version: "3.12"
      - run: python -m pip install "tracebook-conformance==1.1.0"
      - run: make build
      - run: |
          tracebook-conformance qualify \
            --profile fifo-limit-v1 \
            --seed 42 \
            --traces 25 \
            --events-per-trace 200 \
            --candidate-cmd './build/matching-engine --tracebook-stdio' \
            --output-dir artifacts/qualification
```

The repository includes a
[copy-paste workflow with artifact upload](https://github.com/Taz33m/tracebook/blob/main/examples/github-actions/conformance.yml)
and a short
[CI integration guide](https://github.com/Taz33m/tracebook/blob/main/docs/ci.md).
`qualify` prints a concise human summary—profile, fixed and generated counts,
semantic coverage, PASS/FAIL, and reduced-trace details—to the job log. The
workflow uploads the lossless JSON and JUnit bundle for deeper review; it does
not install a JUnit annotation reporter.

## Reference Semantics

The bundled Python engine is intentionally small and inspectable. It supports:

- FIFO and pro-rata allocation;
- limit, market, IOC, and FOK orders;
- cancellation, priority-preserving reduction, and priority-losing replacement;
- configurable self-trade prevention;
- detached queue snapshots and deterministic record/replay;
- stable structured outcomes for validation and lifecycle failures.

It is the executable oracle for declared Tracebook profiles, not a production
exchange engine.

## Who Checks The Reference?

A second, much smaller implementation. The
[exact FIFO specification](https://github.com/Taz33m/tracebook/blob/main/src/tracebook/conformance/exact_spec.py)
restates the written contract using exact decimals and plain lists, and none of
the engine's matching code. CI replays every campaign profile and
separately generated traces through both, and confirms that planted engine
defects are caught.

It covers FIFO, not pro-rata. The same project wrote both, so a shared misreading
of the contract could pass, and agreement on tested traces is evidence rather
than proof. [Read how disagreements are settled](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#checking-the-reference).

## Additional Workbench Tools

The conformance wedge sits on top of useful lower-level tooling rather than
removing it:

| Tool | Use |
| --- | --- |
| [Normalized event replay](https://github.com/Taz33m/tracebook/blob/main/docs/event-replay.md) | Replay CSV, JSON, or JSONL lifecycle streams with source-ID preservation |
| [Coinbase Exchange L3](https://github.com/Taz33m/tracebook/blob/main/docs/coinbase-l3.md) | Validate snapshot/feed sequence and normalize public Level 3 messages |
| [Verified corpora](https://github.com/Taz33m/tracebook/blob/main/docs/corpora.md) | Bind local datasets to manifests, golden states, and reproducible import benchmarks |
| [Performance reports](https://github.com/Taz33m/tracebook/blob/main/docs/performance.md) | Separate generation, matching, lifecycle, memory, and monitoring measurements |
| Local dashboard | Inspect simulation and profiling artifacts without a hosted service |

These tools support correctness investigations. Tracebook does not claim that
local Python timings predict production Rust or C++ latency.

## Research And Citation

The first public
[conformance field note](https://github.com/Taz33m/tracebook/blob/main/docs/field-notes/001-failure-forensics.md)
records the 15,739-to-four-event reduction, external semantic review, public-
package qualification evidence, negative guided-generation result, and claim
boundaries in one citable narrative.

Use [`CITATION.cff`](https://github.com/Taz33m/tracebook/blob/main/CITATION.cff)
for software citation metadata. Release-specific evidence remains bound to its
profile, candidate revision, workload identity, and artifact hashes.

## Project Boundaries

Tracebook is not:

- a production exchange or broker gateway;
- a complete strategy backtester or portfolio platform;
- a realistic multi-agent market economy;
- a source of redistributable exchange data;
- a universal performance ranking for matching engines.

[Read the product position and comparison with adjacent projects](https://github.com/Taz33m/tracebook/blob/main/docs/positioning.md).

## Platform Support

The release matrix runs Python 3.10-3.13 on Ubuntu. Atomic campaign and
qualification bundles rely on descriptor-relative filesystem operations, so
Ubuntu is currently the only release-tested platform for that evidence path.
The implementation fails closed when those operations are unavailable; Windows
qualification artifact publication is not currently supported. Manually
measured macOS runs exist, but macOS is not a release-gated support target.
Other library and CLI surfaces may work elsewhere without constituting a
cross-platform support claim.

## Contributing

Tracebook supports Python 3.10 through 3.13 on the platform boundary above and
maintains [1.x compatibility](docs/api-stability.md). The packaged FIFO proof requires Rust 1.88.0 and a native linker.

```bash
git clone https://github.com/Taz33m/tracebook.git
cd tracebook
python -m venv venv
source venv/bin/activate
python -m pip install -e ".[dev]"
python -m pip install -e "./packaging/tracebook-sim[analysis,capture,dashboard]"
make quality
```

Start with the
[contribution guide](https://github.com/Taz33m/tracebook/blob/main/CONTRIBUTING.md),
the [command reference](https://github.com/Taz33m/tracebook/blob/main/docs/commands.md),
or an [issue](https://github.com/Taz33m/tracebook/issues). Security reports follow
the private process in
[`SECURITY.md`](https://github.com/Taz33m/tracebook/blob/main/SECURITY.md).

## License

[MIT](https://github.com/Taz33m/tracebook/blob/main/LICENSE)
