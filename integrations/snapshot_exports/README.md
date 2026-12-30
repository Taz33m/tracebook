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

## Repeat the pro-rata series

The [series capture](series/main.go) runs the pinned Go engine in pro-rata
mode and wraps the unmodified output of `TakeSnapshot()` with an event
index. It uses 0.01 price ticks, 0.000001 quantity lots, and a fixed clock.
To print [all four checkpoints](../../examples/snapshots/series/fine.jsonl)
from the repository root, run

```sh
(cd integrations/intrepid_orderbook &&
  GOWORK=off GOTOOLCHAIN=local GOPROXY=off go run -mod=readonly ../snapshot_exports/series/main.go fine)
```

Use `coarse` for checkpoints 2 and 4. A second argument repeats the
[four-order cycle](../../examples/snapshots/series/pro-rata.jsonl) with
fresh client IDs, starting at 11. For example, `fine 256` emits 1,024
checkpoints in one engine run. To verify both checked-in files byte for
byte and run the longer comparison with Tracebook, use

```sh
TRACEBOOK_TEST_GO_NATIVE=1 python -m pytest -q tests/test_snapshots_series_native.py
```

| Capture | Pairs compared | Skipped event states | Differences | Last pair |
| --- | ---: | ---: | ---: | --- |
| Every event | 1,024 | 0 | 256 | Match |
| Every second event | 512 | 512 | 0 | Match |

The first difference occurs at event 3, and event 4 matches again.
Each cycle ends with an empty book. These counts apply to this repeated
workload and its sampling offset. Other workloads can expose differences
at different checkpoints.
