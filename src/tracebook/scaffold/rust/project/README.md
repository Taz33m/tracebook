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

### Engines with an absolute-quantity amend

If a native amend preserves priority, you can opt into the two helpers in
[src/lifecycle.rs](src/lifecycle.rs). A matcher-style reduction can use
the following body in `Book::reduce`, with your engine's actual types and
acknowledgment handling.

```rust
crate::lifecycle::reduce_via_amend(self, id, by, at, |book, left| {
    let events = book.native.amend(id, None, Some(Quantity(left)));
    match events.as_slice() {
        [BookEvent::Amended { .. }] => Ok(Execution::Applied(vec![])),
        other => Err(format!("unexpected amend result {other:?}")),
    }
})
```

The callback gets the desired **remaining** lots. A full reduction goes
through your `cancel`. If replacement uses cancel-and-new in your engine,
prefer an atomic replacement call. For an isolated in-memory engine, use
`crate::lifecycle::cancel_and_new(self, change, at, fork)` with a function
`fork(&Book) -> Result<Book, String>` that copies the native state,
configuration and ID mappings. The helper checks the copied queue, calls
`cancel` and `submit` on that copy and keeps it only after acceptance.
Never use shared mutable books or external side effects with this helper.
The queue check cannot detect aliases or hidden state. Both helpers read a
full snapshot for lookup.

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
covers the tested inputs.

## Bind a captured build

For ordinary use, leave both variables below unset. For captured two-run
evidence, point your engine dependency at the current run's captured tree.
For example, a sibling crate can use `matcher = { path = "../candidate" }`.
Refresh and review the lock once after changing the dependency. For each run
use a fresh Cargo target, verify its inputs and set both pins **at build time**.

```sh
TRACEBOOK_CANDIDATE_REVISION="$REVISION" \
TRACEBOOK_CANDIDATE_SNAPSHOT="$SNAPSHOT" \
cargo build --locked --target-dir ../build/target
```

Use the reviewed source revision and the captured tree ID, including
`sha256:` and all 64 lowercase digits. The executable reports this pair on
`ready`. A partial or malformed pair prevents startup. A changed shell
environment cannot relabel an existing executable. Supply the expected
name, revision and snapshot from the evidence plan to the host separately.
A matching handshake verifies what the adapter reports. Inspect the build
inputs to establish which source Cargo actually compiled.
