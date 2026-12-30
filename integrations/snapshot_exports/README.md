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

## Check input prefixes

The Go capture can hash the actual order fields immediately before
`Process`. It projects this fixture's limit orders, integer client and owner
IDs, and integral prices and quantities after converting ticks and lots.
It refuses unsupported fractional amounts. The [Python generator](series/inputs.py)
expands the four checked-in events independently of the Go code. See
[checkpoint inputs](../../docs/snapshots-inputs.md) for the canonical bytes,
coverage and error rules.

Run from the repository root with the cached dependencies described above.

```sh
work=$(mktemp -d)
cycles=4096
mode=fine
period=1
python integrations/snapshot_exports/series/inputs.py "$cycles" > "$work/events.jsonl"
(cd integrations/intrepid_orderbook &&
  GOWORK=off GOTOOLCHAIN=local GOPROXY=off go build -mod=readonly \
    -o "$work/capture" ../snapshot_exports/series/main.go)
"$work/capture" --input-digests "$mode" "$cycles" > "$work/go.jsonl"
tracebook snapshot "$work/events.jsonl" --algorithm pro_rata --emit frames \
  --every "$period" --input-digests > "$work/reference.jsonl"
tracebook diff --frames "$work/reference.jsonl" "$work/go.jsonl" \
  --actual-map examples/snapshots/go/checkpoint-map.json --expect-last "$((cycles * 4))" \
  --input-trace "$work/events.jsonl" --json
```

Expect exit **1** and 4,096 book differences. Both exporters agree on the
commands. To sample every second event, repeat with `mode=coarse` and
`period=2`. That run exits **0**. Both runs give this final prefix digest.

```text
sha256:3e7c9e5fdc7866576fd07ac83b8c7fb0be2218078a27ad9b32cfbd916de6032f
```

The opt-in Go tests above also compare 1,024 events with both sampling
periods. A control changes only the last buyer's owner in the supplied
trace and reference run. All reference book states remain unchanged.
Both comparisons flag the Go declaration at checkpoint 1,024 and exit **2**.

### Cost of checking 16,384 inputs

| Frames | Books only | Compare declarations | Rehash trace | Largest peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 16,384 | 0.662 s | 0.714 s | 0.965 s | 30.97 MiB |
| 8,192 | 0.304 s | 0.334 s | 0.539 s | 31.03 MiB |

These are median wall times at `7359698` on one macOS arm64 host with
CPython 3.12.10 and Go 1.26.5. Each diff ran in a fresh Python process. Three rounds
rotated the order of the three modes. Each used local files, `--json`,
the same native map and `--expect-last 16384`. For books only omit
`--input-digests` on both producers and omit `--input-trace` on the diff.
For declarations use both extended files and replace `--input-trace EVENTS`
with `--input-digests` on the diff.

Timing included CLI startup and report output, excluding the build, replay
and capture. The command used `PYTHONPATH="$PWD/src"` with `python -S -m
tracebook.conformance.cli`. Peak RSS is the highest `/usr/bin/time -l`
measurement in each row. The unextended frame output and JSON diff
matched the bytes from `aca865f` at both sampling periods. Each declaration
added 89 bytes per frame in each compact export. These results describe
one synthetic pro-rata workload with small books and local filesystem caches.
