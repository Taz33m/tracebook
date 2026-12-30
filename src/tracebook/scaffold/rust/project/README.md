# Connect a Rust FIFO engine

Start in this directory with Rust 1.88 or later. Cargo may download the locked
dependencies on the first build.

```sh
cargo build --locked
cargo test --locked --lib
cargo test --locked --test native
```

The library checks should pass. The native tests should **fail** until you
implement the hooks in [src/engine.rs](src/engine.rs). For example, run
`cargo test --test native cancel` to see the missing cancel translation.

## Make the first order rest

1. Add your pinned engine dependency to `Cargo.toml`. For a local crate you
   can run `cargo add --path ../my-engine`. Keep the updated `Cargo.lock`.
2. Set `NAME` and `VERSION` to the engine and revision under test. Put one
   native book in `Book` and initialize it in `Book::open(symbol)`.
3. Implement `snapshot` and `submit`. Run the checks below. The submit test
   expects a bid with ID 31, owner 8, price 101 ticks and quantity 2 units.
   It then checks that a duplicate ID leaves that order intact.

```sh
cargo test --test native snapshot
cargo test --test native submit
cargo build --locked
tracebook-conformance run checks/limit.jsonl --candidate target/debug/tracebook-adapter
```

Rebuild after editing the hooks. If Cargo uses a different target directory,
substitute the actual binary path. Keep diagnostics on stderr. The shared
`rust_protocol` crate owns stdin, stdout, frame checks and state hashes.

## Fill in the remaining translations

The types in [src/input.rs](src/input.rs) and [src/output.rs](src/output.rs)
are available from `crate`. Each call gets `At` with the one-based event index
and optional nanosecond timestamp. The adapter routes symbols independently.

| Hook | What the checks look for |
| --- | --- |
| `submit` | Map source IDs and sides. Return every fill in execution order at the maker price. |
| `snapshot` | Read every native order with remaining lots, source ID, side and owner. Preserve FIFO within each level. The adapter sorts prices and symbols. |
| `cancel` | Remove an active order by source ID. An inactive ID gives `Reason::Inactive`. |
| `reduce` | Remove **by** this many lots. Keep priority on a partial reduction, remove a fully reduced order and reject an excessive decrement. |
| `replace` | Keep omitted fields and owner. Validate before cancel-and-new, keep the source ID, lose priority and return crossing fills. |
| `clear` | Reset only this symbol and its ID mappings. |

Return `Ok(Execution::Applied(fills))` for a successful call, with an empty
vector if there were no fills. Use `Ok(Execution::Rejected(reason, message))`
for a native rejection. Return `Err(message)` when translation fails or your
engine cannot perform the operation. Preserve native differences in the
observations, including a different priority rule or rejection reason.

Prices use integer ticks. At the default tick size of `0.01`, the protocol
snaps `1.015` to 101 ticks by binary64 division and half-even rounding.
Quantities are exact integer lots, with **1 unit = 1,000,000,000,000 lots**.
Zero ticks or lots on submit or replace represent invalid input. Reject them
without disturbing the existing queue. Output precision only rounds reported
quantities. The adapter stops if a positive fill or remainder would become zero.

## Check queue priority and compare

```sh
cargo test --locked --test native trade_priority
cargo test --locked
cargo build --locked
tracebook-conformance run checks/fifo.jsonl --candidate target/debug/tracebook-adapter
```

The priority test reduces the first maker, partially fills it, then replaces
it at the same price. The next sell must fill the second maker first. If
the reported ID differs, compare the fill sequence with the preceding native
snapshot. See [GETTING_STARTED.md](GETTING_STARTED.md) for all bundled checks.

This project targets `fifo-limit-v1` with no self-trade prevention. It stops on
unsupported order instructions and handshake settings. It accepts positive
`u64` IDs, `i64` owners, `u64` ticks and lots, and fixed-point tick sizes with
at most 18 decimal places and a `u64` coefficient. A successful comparison
covers the tested inputs. This starter uses the shared Rust identity fields
for ordinary comparisons and qualification. It cannot attest a captured
source snapshot for an identity-pinned evidence run.
