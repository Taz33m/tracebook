<p align="center">
  <img src="https://raw.githubusercontent.com/Taz33m/tracebook/main/docs/logo.png" alt="Tracebook logo: an open book of order-book rows, with one row out of line" width="150" />
</p>

<h1 align="center">Tracebook</h1>

<p align="center">
  <strong>Find the first order your matching engine gets wrong.</strong>
</p>

<p align="center">
  <a href="https://github.com/Taz33m/tracebook/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Taz33m/tracebook/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://pypi.org/project/tracebook-conformance/"><img alt="PyPI" src="https://img.shields.io/pypi/v/tracebook-conformance?label=PyPI" /></a>
  <a href="https://pypi.org/project/tracebook-conformance/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/tracebook-conformance" /></a>
  <a href="https://github.com/Taz33m/tracebook/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green" /></a>
</p>

[![The Tracebook replay viewer. Two engines report the same fills, and one of them trades with the newer buyer first](https://raw.githubusercontent.com/Taz33m/tracebook/main/docs/replay.png)](https://taz33m.github.io/tracebook/)

Tracebook sends the same orders to your matching engine and to a small
reference engine you can read. It stops at the first difference, explains it,
and cuts the input down to the few orders that cause it. Your engine can be
written in Rust, C++, Java, Go, Python, JavaScript or anything else that reads
and writes lines of JSON.

[**Open the live replay ↗**](https://taz33m.github.io/tracebook/) ·
[Watch the film ↗](https://youtu.be/C9LMJZaNQHQ) ·
[Check your engine](#check-your-engine) ·
[Documentation](#documentation)

## Try it

You need Python 3.10–3.13. The demo runs offline on recordings from real
engines, with nothing to compile. If you have `tracebook-sim` 0.5.x installed,
run `python -m pip uninstall -y tracebook-sim` first.

```sh
python -m pip install "tracebook-conformance==1.1.1"
tracebook demo
```

It checks a recorded iceberg order that an engine reported as `FILLED` while one lot
was still on the book. Another seller then traded with it.
[See what was recorded](https://github.com/Taz33m/tracebook/blob/main/docs/order-state.md).

## Same fills. Wrong order.

[![Watch the 48-second Tracebook film](https://raw.githubusercontent.com/Taz33m/tracebook/main/docs/film.jpg)](https://youtu.be/C9LMJZaNQHQ)

Two builds of one Rust engine traded the same 69 units at the same price and
both finished with an empty book. Totals alone would call that a match.

Two buyers were waiting. The older one had 55 units left after a partial fill,
and the newer one had 14. The older buyer should trade first. One build filled
the newer buyer first.

[Flash's benchmark](https://github.com/flash1-dev/matching-engine-benchmark)
found this defect in `orderbook-rs`, and it has been
[fixed upstream](https://github.com/joaquinbejar/OrderBook-rs/pull/131).
Tracebook cut Flash's 15,739-event history to a
[four-event JSONL reproducer](https://github.com/Taz33m/tracebook/blob/main/integrations/orderbook_rs/regressions/flash-issue-88-reduced.jsonl)
that fails on the affected build and passes on the fixed one.
[Read the case study](https://github.com/Taz33m/tracebook/blob/main/docs/case-studies/orderbook-rs-issue-88.md).

## Check your engine

Generate a starter project in
[Python](https://github.com/Taz33m/tracebook/blob/main/docs/scaffold-python.md),
[Go](https://github.com/Taz33m/tracebook/blob/main/docs/scaffold-go.md),
[Rust](https://github.com/Taz33m/tracebook/blob/main/docs/scaffold-rust.md),
[C++](https://github.com/Taz33m/tracebook/blob/main/docs/scaffold-cpp.md),
[Java](https://github.com/Taz33m/tracebook/blob/main/docs/scaffold-java.md) or
[JavaScript and TypeScript](https://github.com/Taz33m/tracebook/blob/main/docs/scaffold-node.md).

```sh
tracebook scaffold go my-engine
cd my-engine
go build -o adapter .
tracebook doctor . --only limit --candidate ./adapter
```

The starter handles the protocol. You write the part that calls your engine,
and `doctor` tells you what is missing.
[Nine engines](https://github.com/Taz33m/tracebook/blob/main/docs/adapters.md#what-the-trials-measured)
have been connected this way, in 80 to 174 lines each.

Once the checks pass, run the fixed cases and generated order flow for the
behavior your engine supports.

```sh
tracebook qualify --profile fifo-limit-v1 --seed 42 --traces 25 \
  --events-per-trace 200 --output-dir qualification --candidate ./adapter
```

Exit 0 means every case matched. Exit 1 means the engines differed, or the
generated orders didn't cover everything in the profile. The report says which.
For a difference in generated orders, it also saves the original and reduced
input. Exit 2 means the run itself failed. [Choose a profile](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#profile-qualification).

## Compare two exports

You can also start with two files and no adapter. From a checkout of this
repository, run

```sh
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

Order 3 should have been removed. The output also lists what the files could
not show. [Compare your own CSV or JSON](https://github.com/Taz33m/tracebook/blob/main/docs/snapshots.md).

## Connect to agent

Give a coding agent one recorded case. It proposes a regression test, and
Tracebook checks the answer against the evidence. With Go 1.24+, it also runs
the test on the original engines and on corrected copies.

```sh
python -m pip install "tracebook-conformance[agent]==1.1.1"
tracebook agent connect --launch codex
tracebook agent verify reply.json --run-native
```

[Use another agent, MCP or a file](https://github.com/Taz33m/tracebook/blob/main/docs/connect-agent.md).

## Run it in CI

```yaml
- run: python -m pip install "tracebook-conformance==1.1.1"
- run: make build
- run: |
    tracebook qualify --profile fifo-limit-v1 --seed 42 --traces 25 \
      --events-per-trace 200 --output-dir qualification \
      --candidate ./build/my-adapter
```

Copy the [complete workflow](https://github.com/Taz33m/tracebook/blob/main/examples/github-actions/conformance.yml) to
keep the reports with each run, or read the [CI guide](https://github.com/Taz33m/tracebook/blob/main/docs/ci.md).

## What it compares

| Part | What is checked |
| --- | --- |
| **Results** | Accepted or rejected, and why |
| **Trades** | Who traded with whom, in order, at what price and size |
| **The book** | Every resting order, in queue order, with its remaining size |
| **Changes** | New, cancel, reduce, replace, clear and duplicate requests |
| **Order types** | Limit, market, IOC, FOK and self-trade prevention |

It checks behavior, not speed. A difference means the two engines follow
different rules. It doesn't decide which one is right.

[See every engine tested so far](https://github.com/Taz33m/tracebook/blob/main/docs/engines.md), including the
differences that remain.

## Documentation

| To do this | Read |
| --- | --- |
| Connect an engine | [Adapters](https://github.com/Taz33m/tracebook/blob/main/docs/adapters.md) and the [protocol](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#protocol-version-1) |
| Check order statuses in a log | [Order state](https://github.com/Taz33m/tracebook/blob/main/docs/order-state.md) |
| Replay a native command log | [Recordings](https://github.com/Taz33m/tracebook/blob/main/docs/recording.md) |
| Compare two versions of an engine | [Revisions](https://github.com/Taz33m/tracebook/blob/main/docs/revisions.md) |
| Shrink a failure without losing the regression | [Paired reduction](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#compare-against-a-passing-control) |
| Step through your own run in the browser | [Replay comparison](https://github.com/Taz33m/tracebook/blob/main/docs/replay-comparison.md) |
| Test a market-data book mirror | [Book replay](https://github.com/Taz33m/tracebook/blob/main/docs/book-replay-conformance.md) |
| Simulate, benchmark or replay market data | [Commands](https://github.com/Taz33m/tracebook/blob/main/docs/commands.md) |
| See how the reference engine is checked | [Checking the reference](https://github.com/Taz33m/tracebook/blob/main/docs/conformance.md#checking-the-reference) |
| Understand the code | [Architecture](https://github.com/Taz33m/tracebook/blob/main/docs/architecture.md) |

The simulator, benchmarks and market-data tools are in a second package.

```sh
python -m pip install "tracebook-sim==1.1.1"
```

## Limits

Passing a profile covers that profile, that build and those orders. It doesn't
certify an exchange or test latency, durability or network behavior. Tracebook
doesn't place orders or hold exchange credentials.

Releases are tested on Ubuntu with Python 3.10–3.13. Qualification reports
aren't supported on Windows, and macOS is only tested by hand.
[Support details](https://github.com/Taz33m/tracebook/blob/main/SUPPORT.md).

## Contributing

Bug reports, engine results and blocked attempts are all useful. Start with the
[contribution guide](https://github.com/Taz33m/tracebook/blob/main/CONTRIBUTING.md) or
[report an engine](https://github.com/Taz33m/tracebook/issues/new?template=engine_qualification.yml).
Report security problems [privately](https://github.com/Taz33m/tracebook/blob/main/SECURITY.md). To cite Tracebook, use
[`CITATION.cff`](https://github.com/Taz33m/tracebook/blob/main/CITATION.cff).

[MIT license](https://github.com/Taz33m/tracebook/blob/main/LICENSE)
