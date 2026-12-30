# Compare two book exports

Use the same market and event boundary. If your units or depth cutoffs
differ, declare the conversion or comparison window below. Comparing a
known-good build with today's export answers a narrower question than
checking an engine against the matching protocol. Even if both books
agree, both engines could share a defect.

Install from a current checkout with `python -m pip install .` in a clean
Python 3.10–3.13 environment. The two commands below are also available
as subcommands of `tracebook-conformance`. They run locally.

If two final books agree, [compare a series of checkpoints](snapshots-series.md)
to find earlier size or queue differences. The worked example catches an
allocation difference one event before both books empty.

## Save a comparison for review

Append `--html difference.html` to any `tracebook diff` command. Open the
result directly in a browser to review or print it. No server, scripts
or uploads are involved. Inspect **Coverage** to see which questions the
files could answer. For a series, the report details the first observed
difference and summarizes the other checkpoints.

The command still prints text or `--json` and returns **0** for agreement,
**1** for a difference and **2** for invalid input or a write error. Choose a
new path. Tracebook refuses to overwrite an existing file. The HTML can
contain symbols, participant and order IDs, fills, field mappings and
quantities. Treat it like the exports when sharing.

## Find an unexpected ask

A buyer's own sell order remained on the book after a trade. The [CSV
export](../examples/snapshots/native.csv) reproduces price, size and ID from
the Go build at `ce1d453c` on the [six-event trace](../integrations/regression_pairs/changed-go.jsonl).
The reference removes both of the buyer's own asks before allocation.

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

This example exits **1**. A match on the checked fields exits **0**.
Invalid input, inconsistent capabilities or unreadable files exit **2**.
Use `--json` for the complete report or `--limit 10` for the first ten
changed price levels in terminal output.

## Start with one export

If you can supply the input events, generate a baseline with the
[reference engine](conformance.md). Use the same algorithm, tick size,
precision and self-trade policy as the run you captured. To compare
checkpoints, add `--at N` to include the first N events. The whole input
is validated. Zero selects the initial book.

```sh
d=examples/snapshots
tracebook snapshot integrations/regression_pairs/changed-go.jsonl \
  --algorithm pro_rata --self-trade-policy CANCEL_RESTING |
  tracebook diff - "$d/native.csv" --actual-map "$d/columns.json"
```

A single dash accepts one UTF-8 book on standard input. Use `set -o pipefail`
in Bash to retain an upstream failure.

## Use files from your own engine

| Shape | Example |
| --- | --- |
| JSON price levels | `{"symbol":"X","bids":[["100","2"]],"asks":[]}` |
| JSON resting orders | `{"symbol":"X","bids":[{"price":100,"quantity":2,"order_id":"a"}],"asks":[]}` |
| Multi-market JSON | `{"books":[{"symbol":"X","bids":[],"asks":[]}]}` |
| Flat JSON | `[{"symbol":"X","side":"BUY","price":100,"quantity":2}]` |
| CSV header | `symbol,side,price,quantity,order_id,owner` |

Use `.csv` for CSV files. In flat rows, side accepts bid, buy, ask or sell
in any case. Use `--symbol X` to supply a missing single market or check
existing names. Explicitly empty markets count toward coverage. A flat
file with zero orders needs `--symbol` to describe an empty market.

Use `--expected-map` and `--actual-map` independently. A
[plain map](../examples/snapshots/columns.json) names the source column
for each canonical field. Unmapped names keep their defaults.
`remaining_quantity` takes precedence over `quantity` unless explicitly
mapped. If `remaining_qty` is present, select the intended field explicitly.
A column can supply only one field. Nested rows inherit symbol and side.

Prices, sizes and unit multipliers must be positive, below 1e64 and exact
to at most 64 decimal places, including after conversion. Omit zero-size
levels. File comparison uses fixed-point integers. Reference event replay
retains the engine's own numeric semantics.

Price-level rows at the same price are added together. With order IDs,
file order within a price must represent queue priority. Duplicate IDs
within a symbol are invalid. A string ID such as `"001"` keeps its zeros.
When only one nonempty side supplies IDs, choose `--depth-only` explicitly
to discard identity. Owners can be compared when both exports supply
them for every order. With IDs enabled, `--json` reports `order_coverage`.
This counts IDs shared at the same symbol, side and price, levels with at
least two shared IDs, and owners compared. If no IDs overlap at a level,
there is no evidence about relative priority or ownership there. Other
fields, including timestamps, are outside the comparison.

## Compare native units without rewriting the export

The [five-event example](../examples/snapshots/go/events.jsonl) partially
fills the first bid. In the [raw Go export](../examples/snapshots/go/orders.json)
that order has `quantity=3000000` and `remaining_qty=1750000`. Comparing
submitted size would show 5.75 units at 100.25. The actual depth is 4.5.

This [order map](../examples/snapshots/go/order-map.json) selects client
IDs, original users and remaining lots. The conversion factors multiply
the raw price and quantity.

```json
{
  "fields": {
    "quantity": "remaining_qty",
    "order_id": "client_order_id",
    "owner": "user_id"
  },
  "price_unit": "0.01",
  "quantity_unit": "0.000001"
}
```

The [recovery checkpoint](../examples/snapshots/go/checkpoint.json)
contains those same orders inside `Orders`. The
[checkpoint map](../examples/snapshots/go/checkpoint-map.json) also names
the wrapper field and the enclosing `Symbol`.

```sh
d=examples/snapshots/go
tracebook snapshot "$d/events.jsonl" --emit frame |
  tracebook diff - "$d/checkpoint.json" --actual-map "$d/checkpoint-map.json"
```

```text
Match across 3 price levels
Actual  quantity from remaining_qty, price_unit 0.01, quantity_unit 0.000001
Event checkpoint  expected 5, actual unknown
Checked  depth, orders, priority, owners
Unchecked  fills, outcomes, intermediate_state, checkpoint
```

The comparison exits 0. The two books agree, but the native file does
not prove how many input events produced it. In this run the depth
export's sequence was 4 after five events. To check event counts, supply
[protocol snapshot frames](conformance.md#protocol-version-1) on both
sides. `snapshot --emit frame --at N` includes that index. Conflicting
indexes exit 2. Equal indexes alone cannot prove the input traces agree.

The native [L3 view](../examples/snapshots/go/l3.json) uses engine IDs
1 and 2 where the [client export](../examples/snapshots/go/orders.json)
uses 81 and 92. The following command exits 1. Add `--depth-only` to
compare only the amounts and observe a match.

```sh
d=examples/snapshots/go
tracebook diff "$d/orders.json" "$d/l3.json" \
  --expected-map "$d/order-map.json" --actual-map "$d/l3-map.json"
```

### Compare different depth cutoffs

```sh
d=examples/snapshots/go
tracebook diff "$d/depth.json" "$d/top.json" --levels-per-side 1
```

The best bid and ask agree. The comparison omits one deeper bid from the
first file. `--levels-per-side N` selects the best N prices independently
on every side of every symbol, including the entire queue at each price.
Every input row is validated. The report includes the omitted level counts
in `scope`. `--limit N` only shortens terminal output.

### Configure a different layout

To use options, put column names under `fields` as in the example above.
All selectors are exact field names, with no path evaluation. Maps apply
only to the book they accompany. JSON reports include the effective maps
under `projections`.

| Option | Use |
| --- | --- |
| `price_unit`, `quantity_unit` | Multiply prices and quantities by these factors, each defaulting to 1. Works for CSV, JSON objects and price pairs. |
| `side_values` | Supply the entire case-sensitive vocabulary for flat rows, e.g. `{"1":"bid","2":"ask"}`. JSON integers and CSV strings use the same keys. Both sides must be defined. |
| `rows`, `symbol_field` | Select one flat order array and optionally its enclosing market field. The market must agree with row symbols and `--symbol`. |
| `null_rows_empty` | Set to `true` only if the named market's exporter writes an empty array as JSON null. Requires `rows` and `symbol_field`. A missing array remains invalid. |
| `book` | Select one object containing bids and asks, e.g. the [Rust package map](../examples/snapshots/rust/snapshot-map.json). Cannot be combined with `rows`. |
| `price_keys` | Set to `true` for [depth objects keyed by price](../examples/snapshots/rust/serde-map.json). Each level must repeat the same price. Numeric aliases such as `1` and `1.0` cannot coexist. |

For a level with an embedded order list, explicitly select its aggregate
quantity. The Rust maps compare `visible_quantity` only. A match says
nothing about hidden reserves, embedded orders or pending stops.
[Repeat the native export checks](../integrations/snapshot_exports/README.md)
to see the Go captures and the two Rust layouts.

## Catch a wrong fill or a rejection

The [historical FIFO case](case-studies/issue-88/affected.md) has two
empty final books and a different first buyer. Compare ordered executions
with `--fills expected-fills.json actual-fills.json`. Each file is a JSON
array, one object per execution, with `symbol`, `buy_order_id`, `sell_order_id`,
`price` and `quantity`. Flattening fills loses event boundaries.

A rejected order may leave no execution or resting quantity. With
`--outcomes expected-outcomes.json actual-outcomes.json`, supply one
object per event in order, e.g. `{"status":"applied"}` or
`{"status":"rejected","reason":"INVALID_ORDER"}`. Messages are ignored.
Generate either reference log with `snapshot --emit fills` or
`snapshot --emit outcomes` on the same inputs and configuration.
Use comparable units and source IDs for both logs. With an indexed
snapshot, the corresponding outcome count must equal its index.
`--symbol` also verifies the market on each supplied fill.

[See what these exports missed on eight native builds](../integrations/regression_pairs/README.md#what-a-file-only-comparison-can-see).
Use [the live protocol](conformance.md) to check each intermediate state,
associate fills with triggering orders and minimize a failing trace.
