# Catch differences that disappear before the last event

Two sellers post 1 and 2 units at 100. A buyer takes 1, then another
takes the remaining 2. The books finish empty and the totals agree at
every step. How did each engine split the first trade?

[Step through the captured orders](https://taz33m.github.io/tracebook/checkpoints.html).
Select **Totals** at event 3, then switch back to **Orders**. Both
observations show two units left. Only one shows which seller has them.
Select **Every 2nd event** to see why the same run can pass a sparser check.

## Compare every checkpoint

Run this from a checkout with Tracebook installed. The
[Go export](../examples/snapshots/series/fine.jsonl) is already captured.
The [map](../examples/snapshots/go/checkpoint-map.json) selects remaining
lots and client order IDs from each native checkpoint.

```sh
set -o pipefail
d=examples/snapshots
tracebook snapshot "$d/series/pro-rata.jsonl" --algorithm pro_rata --emit frames |
  tracebook diff --frames --expect-last 4 - "$d/series/fine.jsonl" \
    --actual-map "$d/go/checkpoint-map.json" --html allocation.html
```

```text
Different at 1 of 4 checkpoints
Actual  quantity from remaining_qty, price_unit 0.01, quantity_unit 0.000001
First observed difference at event 3 (previous match 2, next match 4)
TEST ASK @ 100
  expected 2, orders 2
  actual   2, orders 2
  order 11  0.666666666667 -> 0.666666
  order 12  1.333333333333 -> 1.333334
Last checkpoint 4 matches (verified --expect-last 4)
Event states through 4  4 sampled, 0 skipped (largest skip 0)
Checked checkpoints  depth 4, orders 3, priority 2, owners 3
Unchecked  input_trace, fills, outcomes, after_last_checkpoint, initial_state
```

This exits **1** and writes [the standalone report](https://taz33m.github.io/tracebook/pro-rata.html)
to a new file named `allocation.html`. Change the filename on repeat runs.
The report shows the last matching checkpoint before the difference and
the first match after it. A match at event 4 does not rule out an earlier
difference.

At event 3, the reference reports twelve decimal
places and Go allocates whole millionths. The remaining quantities differ.
The result alone cannot determine which allocation policy you want.

Add `--depth-only` to the diff to compare totals. That exits **0** for
these four frames. Sampling every other event also exits **0**, this time
with two skipped event states.

```sh
tracebook snapshot "$d/series/pro-rata.jsonl" --algorithm pro_rata --emit frames --every 2 |
  tracebook diff --frames --expect-last 4 - "$d/series/coarse.jsonl" \
    --actual-map "$d/go/checkpoint-map.json"
```

To repeat the capture and a 1,024-event run, see the
[native checks](../integrations/snapshot_exports/README.md#repeat-the-pro-rata-series).

## Supply your own frames

Export one UTF-8 JSON object per line for each build. Use one format
per file. A pair can combine either format.

* By default a protocol snapshot has exactly `type`, `index` and `state`, as emitted by
  `snapshot --emit frames`. The state uses canonical fields and units.
* For native exports, put each [JSON book](snapshots.md#use-files-from-your-own-engine)
  under `book`, alongside the event `index`. A map applies inside `book`.
  This example exports a bid, then an empty market.

```jsonl
{"index":2,"book":{"symbol":"X","bids":[[100,2]],"asks":[]}}
{"index":4,"book":{"symbol":"X","bids":[],"asks":[]}}
```

Indexes count input events processed, including rejections. Index 0 is
the initial state. Supply nonnegative JSON integers in strictly increasing
order. Give both files exactly the same indexes. An engine sequence number
may count something else. Count input events at the point of capture.

Use `--expected-map`, `--actual-map`, `--symbol` and `--levels-per-side`
as for [a single dump](snapshots.md). Keep order ID and owner availability
consistent across all nonempty frames of each file. If only one side has
order IDs at an otherwise comparable checkpoint, choose `--depth-only`
explicitly to compare totals. Empty markets still matter. An initial
reference state has no symbols, so a precreated empty market will differ.

```sh
tracebook diff --frames before.jsonl after.jsonl --expect-last 1200 --json
```

Use an independently known event count for `--expect-last`. If both files
end at 1,000, an unguarded comparison can still match. The command above
exits **2** for that pair. It also rejects files that go past 1,200.
Matching indexes cannot establish that both builds replayed the same
inputs. To compare the commands as well, [include input prefix digests](snapshots-inputs.md)
with `snapshot --emit frames --input-digests` and verify both exports
with `diff --frames --input-trace EVENTS`.

## Generate and interpret samples

`snapshot --emit frames` runs one replay. It emits every post-event state
by default. Add `--every N` for positive multiples of N and `--initial`
for index 0. The final state is always included once. For example,
`--every 3 --at 8 --initial` emits 0, 3, 6, 8. Empty input and `--at 0`
emit only 0. The full input is parsed even with `--at`. If export fails,
discard any prefix already written. In CI, check that the producer
succeeded before trusting the diff.

`diff --frames` consumes one pair at a time. One path may be `-` for
standard input. A blank line, malformed frame, empty stream, or alignment
error anywhere returns **2** without a partial report. An observed
difference returns **1**, even after later matches. Otherwise the
comparison returns **0**. Fill and outcome logs require a separate
[single snapshot comparison](snapshots.md).

With `--json`, read `tracebook.snapshot.series_diff` schema version 1.

* `checkpoints` and `different_checkpoints` count pairs. `last_matches`
  describes only the pair at `last_index`. `expected_last_index` is present
  when the end guard passed.
* `first_difference` is null on a match. Otherwise it contains a one-based
  file position, event `index`, `previous_match`, `next_match` and the
  single-checkpoint `report`. Missing neighbors are null. The earliest
  observed difference may follow the actual triggering event. `--limit`
  only shortens the text view of that first difference.
* `sampling` counts sampled and skipped states from event 1 through
  `last_index`. `largest_skip` includes any gap before the first sample.
  Initial state 0 counts as a checkpoint only.
* `checked_checkpoints` counts evidence by field. Priority requires at
  least two shared IDs at the same symbol, side and price. Owners require a
  shared ID there with both owners available. `order_coverage` and omitted
  level counts under `scope` sum observations across checkpoints, so the
  same order or price can count many times.
* `unchecked` names limits, including any unsampled states. A successful
  end guard covers the requested boundary only. Neither fills, rejection
  reasons nor anything beyond that boundary can be verified from books.
