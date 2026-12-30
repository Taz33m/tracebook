# Rust adapter walkthrough

Generate a standalone FIFO adapter in a new directory with the development
CLI and Rust 1.88 or later.

```sh
tracebook-conformance scaffold rust my-adapter
cd my-adapter
cargo build --locked
cargo test --locked --lib
cargo test --locked --test native cancel
```

The last command should fail with `implement Book::cancel in src/engine.rs`.
Start in [the generated guide](../src/tracebook/scaffold/rust/project/README.md).
The [six hooks](../src/tracebook/scaffold/rust/project/src/engine.rs) receive
integer ticks, lots, source IDs and event timing. The generated code handles
book routing, canonical ordering and the [existing Rust protocol](../integrations/rust_protocol).
Each observation hashes the live native snapshot, including after rejection.

## Try an actual engine

The [matcher trial](../integrations/scaffold_rust/engine.rs) replaces just
`src/engine.rs`. It uses [gocronx/matcher](https://github.com/gocronx/matcher/tree/b8d48356c8a2677e0d8a1965d754e3c4884bb947)
at its [MIT-licensed pin](https://github.com/gocronx/matcher/blob/b8d48356c8a2677e0d8a1965d754e3c4884bb947/LICENSE).
Review the code before running it. Cargo and the candidate run with your
permissions. From the Tracebook repository root, with default Cargo target
paths, run the following in a shell.

```sh
set -eu
trial=$(mktemp -d)
tracebook-conformance scaffold rust "$trial/adapter"
cp integrations/scaffold_rust/engine.rs "$trial/adapter/src/engine.rs"
cp integrations/gocronx_matcher/Cargo.lock "$trial/adapter/Cargo.lock"
cd "$trial/adapter"
cargo add matcher --git https://github.com/gocronx/matcher.git \
  --rev b8d48356c8a2677e0d8a1965d754e3c4884bb947
cargo test --locked
cargo build --locked
tracebook-conformance run checks/fifo.jsonl --candidate target/debug/tracebook-adapter
tracebook-conformance qualify --profile fifo-limit-v1 --suite-version v2 \
  --seed 42 --traces 25 --events-per-trace 200 --timeout 10 \
  --output-dir "$trial/qualification" --candidate target/debug/tracebook-adapter
```

`cargo add` updates the copied lock for this project. The trial submits native
limits, calls `cancel` and uses `amend` only for partial reductions. A replace
validates before cancel-and-new. The snapshot reader accepts visible limit
records from the pinned [v1 layout](https://github.com/gocronx/matcher/blob/b8d48356c8a2677e0d8a1965d754e3c4884bb947/src/book/snapshot.rs).
It preserves per-level FIFO order and joins source owners by order ID. These
assumptions are specific to the pinned version. See the [maintained matcher
integration](../integrations/gocronx_matcher/README.md) for the wider scope
and open upstream questions. This trial supports `fifo-limit-v1` only.

## Rehearsal results and failure checks

Two local builds produced byte-identical qualification reports for the command
above, with 3/3 fixed cases, 25/25 traces, 5,000 generated events and 10/10
capabilities. The qualification ID on Tracebook 0.8.0 was
`sha256:7d7b51bb803388afba379a1a5d0d1b1f72d1d0621868d8eb75c7061831194eb2`.

The initial translation measured 150 physical Rust lines, including comments and blank
lines, plus the dependency pin. An agent rehearsal on macOS arm64 with Rust
1.88.0 and Python 3.12.10 took 38 seconds from rendering a fresh project
through writing the translation and comparing the 10-event `fifo-lifecycle`
trace. Qualification finished at 54 seconds after moving `--output-dir`
before `--candidate`. The agent had already reviewed the upstream API and
existing adapter, implemented the generator and populated the Cargo cache.
These local timings exclude that work and give no estimate for an unfamiliar
engine or independent maintainer. This trial exercised ordinary qualification
without source-snapshot identity fields.

Run the optional native checks from a development checkout.

```sh
TRACEBOOK_TEST_SCAFFOLD_RUST=1 python -m pytest tests/test_scaffold_rust*.py
```

The tests compile unfinished, completed and deliberately faulty projects.
One fault writes each seller ID into the buyer field. The generated priority
test fails and the host reports `$.observation.trades[0].buy_order_id` at
event 5 of `fifo-lifecycle` with expected ID 2 and actual ID 3. Other faults
treat a decrement as a target quantity, cancel before validating a replacement,
create an order on a rejected cancel, or report a fill during replacement cancellation.

## Compare two native translations

The [orderbook-rs trial](../integrations/scaffold_rust/orderbook.rs) uses
the same generated tests and the pinned MIT releases of
[orderbook-rs 0.12.0](https://github.com/joaquinbejar/OrderBook-rs/blob/0e44b5b2334a6878c6a7e57491c4dfb7e2df4d72/LICENSE)
and [pricelevel 0.9.1](https://github.com/joaquinbejar/PriceLevel/tree/5ee60e66378d5aa861a07e573bee19a6d48b4e97).
Run the second trial with these flags in a development checkout.

```sh
TRACEBOOK_TEST_SCAFFOLD_RUST=1 TRACEBOOK_TEST_SCAFFOLD_ORDERBOOK=1 \
  python -m pytest tests/test_scaffold_rust_native.py -k second_native
wc -l integrations/scaffold_rust/{engine,orderbook}.rs
```

| Translation | Native fills and snapshots | Original lines | With helpers |
| --- | --- | ---: | ---: |
| matcher | Read event records and decode binary queues. Join owners by ID. | 150 | 117 |
| orderbook-rs | Read per-submit results and typed queue snapshots. Recover owners from the last eight bytes of the native user ID. | 185 | 156 |

Both trials opt into [two lifecycle helpers](../src/tracebook/scaffold/rust/project/src/lifecycle.rs).
They use the current native remainder when converting a decrement to a new
absolute quantity or filling in a missing replacement field. They still
call the engine to amend, cancel or submit. Lookup takes one extra native
snapshot per reduce or replace. An engine with a direct lookup or different
replacement rules can implement the hooks itself.

Line counts include comments, blank lines and the orderbook-rs boundary
test. They exclude dependency pins and generated files, including the
63-line helper module. They measure how much code each author supplies.
Each trial produced the same qualification bytes before and after adopting
the helpers for the seed-42 workload above. The orderbook-rs trial used
ordinary qualification ID
`sha256:ad814718bc64ad58020d5b7242ebcab5146f5261e97f41adc20faced99b9cc02`.

The initial orderbook-rs submit check reported `expected InvalidOrder,
received Applied([])`. This pin accepts a native price of zero ticks. The
translation now checks the wire's invalid-input sentinel before submission,
as the [maintained adapter](../integrations/orderbook_rs/src/adapter.rs)
does during price conversion. A separate test calls the native API directly
and keeps its zero-price acceptance visible.
