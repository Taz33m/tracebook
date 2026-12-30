# Repeat the native export checks

The [Go capture](capture.go) calls the pinned
[`intrepidkarthi/orderbook` v0.26.0](../intrepid_orderbook/go.mod)
directly. It submits the five [example orders](../../examples/snapshots/go/events.jsonl)
as integer ticks and lots. A fixed clock keeps the JSON reproducible.
The [test](../../tests/test_snapshots_native.py) first verifies all six raw
fixtures byte for byte. The ordinary Python tests use the checked-in exports
and need no Go installation.

From a development checkout with Go 1.23.5 or newer and the pinned Go
modules already cached, run

```sh
TRACEBOOK_TEST_GO_NATIVE=1 python -m pytest -q tests/test_snapshots_native.py
```

To capture one file for inspection, choose `orders`, `checkpoint`, `empty`,
`depth`, `top` or `l3`. For example, this prints the recovery checkpoint.

```sh
(cd integrations/intrepid_orderbook &&
  GOWORK=off GOTOOLCHAIN=local GOPROXY=off go run -mod=readonly ../snapshot_exports/capture.go checkpoint)
```

## Use local Rust fixtures

The [visible-depth tests](../../tests/test_snapshots_levels.py) include
small synthetic examples. An optional test reads five upstream exports
from the locally cached `orderbook-rs` **0.16.1** crate, source commit
[`72c88bfff67f`](https://github.com/joaquinbejar/OrderBook-rs/tree/72c88bfff67f039b36e3adf8ccd8914829ebfbf0/src/orderbook/tests/fixtures).
These checks exercise the crate's published test files. They neither
build the Rust engine nor validate a snapshot checksum.

Point `crate` at that unpacked crate. From the repository root, run

```sh
crate=/path/to/orderbook-rs-0.16.1
d="$crate/src/orderbook/tests/fixtures"
TRACEBOOK_ORDERBOOK_RS_FIXTURES="$d" python -m pytest -q tests/test_snapshots_levels.py
maps=examples/snapshots/rust
tracebook diff "$d/book_serde_0_13_1.json" "$d/snapshot_v3_0_13_1.json" \
  --expected-map "$maps/serde-map.json" --actual-map "$maps/snapshot-map.json"
```

The two formats agree on three visible levels. The BTC/USD ask at 100
has visible quantity 3 and hidden quantity 20. The maps select only
`visible_quantity`, so changing the hidden reserve cannot change this
comparison. The next pair differs on that same visible ask, 3 versus 6,
and exits 1.

```sh
tracebook diff "$d/snapshot_v3_0_13_1.json" "$d/snapshot_v4_0_14_pre286.json" \
  --expected-map "$maps/snapshot-map.json" --actual-map "$maps/snapshot-map.json"
```

These files are examples of different states, with no shared input trace
asserted. The test also compares the displayed depth in
`snapshot_v4_resting_trailing_stop.json` and
`snapshot_v5_0_14_0_pending_stops.json`. It makes no claim about pending
stops, owner data, order priority or matching behavior.
