# gocronx/matcher Adapter

This integration drives [`gocronx/matcher`](https://github.com/gocronx/matcher)
through Tracebook's version 1 NDJSON process protocol. The dependency is pinned
to commit `b8d48356c8a2677e0d8a1965d754e3c4884bb947` (`matcher 0.2.0`) and the
toolchain is pinned to Rust 1.88.0.

Framing, protocol validation, and canonical state hashing come from the shared
[`rust_protocol`](../rust_protocol) crate. This crate contains only the matcher
translation boundary and engine-specific state reconstruction.

The adapter qualifies for `fifo-limit-v1` and `fifo-decimal-v1`: FIFO limit orders,
partial fills, cancellation, quantity reduction, priority-losing replacement,
clear, duplicate active IDs, inactive lifecycle requests, and independent symbol
books.

## Reproduce The Qualification

From the repository root:

```bash
cd integrations/gocronx_matcher
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked

tracebook-conformance qualify \
  --profile fifo-limit-v1 \
  --seed 42 \
  --traces 25 \
  --events-per-trace 200 \
  --candidate-cmd ./target/release/tracebook-gocronx-matcher \
  --output-dir .tracebook/qualification
```

The frozen run produces 3/3 passing fixed cases, 25/25 conformant generated
traces, 10/10 covered capabilities, and 28 candidate process runs.

The same command with `--profile fifo-decimal-v1` and a new `--output-dir` uses
two-decimal quantities up to 20,000.00 and gives the same counts. With the 0.7.4
reference version its qualification ID is
`sha256:8185c5979d61f671ceae40b1d7e2d33156b51e8184bfff06cddbd3fad27553e2`
and its campaign ID is
`sha256:65451ec20feefb54f74f2f7e194170ab6b77ff0e5f2a7370ba91d1219827dbf6`.

## Translation Boundary

| Tracebook operation | `matcher` API |
| --- | --- |
| `new` | `OrderBook::submit_events` |
| `cancel` | `OrderBook::cancel_events` |
| `reduce` | partial reduction via `OrderBook::amend`; full reduction via `cancel_events` |
| `replace` | validated `cancel` followed by `submit_events` under the same ID |
| `clear` | replace the symbol's `OrderBook` |
| full queue state | decode snapshot format version 1, then canonicalize bids descending and asks ascending |

The adapter scales prices into integer ticks and quantities into fixed
twelve-place native lots. `quantity_decimal_places` controls output rounding
only; it never rounds submitted order, reduction, or replacement quantities.
If normalization would turn a positive fill or remainder into zero, the session
fails with an adapter error before emitting that invalid observation. Use enough
output precision for the trace; this does not round or resubmit native orders.
For example, at output precision zero, crossing a `2.4` buy with a `3.5` sell
leaves native quantity `1.1`, reported as `1`. Nonrepresentable quantities are
rejected before submission, and invalid replacement quantities preserve the
existing order. See the shared crate's [numeric boundary](../rust_protocol/README.md)
for range and precision limits, including accepted configurations that remain
unqualified.

Source owners are retained in adapter metadata because
`matcher` does not store them, then reconciled against the native snapshot after
every event.

## Open Contract Questions

The adapter is intentionally explicit about two assumptions awaiting an upstream
answer in [`gocronx/matcher` issue #7](https://github.com/gocronx/matcher/issues/7):

1. `OrderBook::snapshot()` format version 1 is used as the complete FIFO
   observation surface. The upstream source documents FIFO emission and
   round-trip preservation, but has not yet confirmed the byte layout as a
   stable public inspection contract.
2. Tracebook replacement is modeled as cancel followed by resubmission under the
   same `OrderId`. This produces the required priority loss but has not yet been
   confirmed as the maintainer's preferred external representation.

The qualification proves behavior at the pinned revision. It does not convert
those assumptions into promises about future upstream releases.

## Scope

The public qualification claims are only `fifo-limit-v1` and `fifo-decimal-v1`. The
adapter can translate MARKET, IOC, and FOK submissions, but `fifo-full-v1` is not
part of this evidence bundle. `matcher` has no pro-rata or Tracebook STP policy surface, so those
profiles are rejected during the protocol handshake rather than silently
approximated.
