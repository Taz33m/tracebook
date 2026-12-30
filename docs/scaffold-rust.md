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

The translation measured 150 physical Rust lines, including comments and blank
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
or create an order on a rejected cancel.
