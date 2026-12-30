# Compare two book exports

Use the same market, units, depth cutoff and event boundary. Comparing a
known-good build with today's export answers a narrower question than
checking an engine against the matching protocol. Even if both books
agree, both engines could share a defect.

Install from a current checkout with `python -m pip install .` in a clean
Python 3.10–3.13 environment. The two commands below are also available
as subcommands of `tracebook-conformance`. They run locally.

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
Checked  depth, orders, priority
Unchecked  owners, fills, outcomes, intermediate_state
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

For flat rows use `--expected-map` and `--actual-map` independently. Each
takes a [JSON object](../examples/snapshots/columns.json) mapping a
canonical field to an exact source column. Unmapped names keep their
defaults. If both original and remaining quantity exist, the field
`remaining_quantity` wins unless quantity is explicitly mapped. Convert
side codes or scale ticks to the same units before exporting. Prices and
sizes must be positive, below 1e64 and exact to at most 64 decimal places.
Omit zero-size levels. Input arithmetic uses fixed-point integers. Reference
event replay retains the engine's own numeric semantics.

Price-level rows at the same price are added together. With order IDs,
file order within a price must represent queue priority. Duplicate IDs
within a symbol are invalid. A string ID such as `"001"` keeps its zeros.
When only one nonempty side supplies IDs, choose `--depth-only` explicitly
to discard identity. Owners are compared if both exports provide them for
all orders. Other fields, including timestamps, are outside the comparison.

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

[See what these exports missed on eight native builds](../integrations/regression_pairs/README.md#what-a-file-only-comparison-can-see).
Use [the live protocol](conformance.md) to check each intermediate state,
associate fills with triggering orders and minimize a failing trace.
