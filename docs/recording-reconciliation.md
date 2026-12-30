# Compare a native order book with a numbered replay

Use `tracebook record reconcile` when you translated UUIDs, padded client IDs
or text owners with [first-seen numbering](recording-identifiers.md).
It reads the **same complete command recording** again and looks up IDs in
**one independently observed final book**. Its output is a JSON input for
[`tracebook diff`](snapshots.md). A successful reconciliation means every
reported order could be represented. Run the diff to find disagreements.

## Try a match

Run from the repository root with Tracebook installed. The
[synthetic commands](../examples/recording/ids/open/commands.jsonl)
cancel the first order and trade against a later bid. Numbering the
[export](../examples/recording/ids/open/observed.json) in file order would
give the first surviving UUID number 1. Its recording number is 2, even
when it rests on two different symbols.

The [recording mapping](../examples/recording/ids/reviewed.json) identifies
the command fields and enables `first_seen`. The separate
[book mapping](../examples/recording/ids/open/columns.json) selects
`client_ref`, `desk` and remaining lots (`leaves`), then converts ticks
and lots to prices and quantities. The example exporter omits the desk
only for anonymous participants.

```bash
demo=examples/recording/ids/open
mapping=examples/recording/ids/reviewed.json
work=$(mktemp -d)

tracebook record check "$demo/commands.jsonl" --mapping "$mapping" \
  --expected "$demo/expected.jsonl" --include-source-digest \
  --output "$work/check.json"

read_recording_pin() {
  python -c 'import json, sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1" \
    < "$work/check.json"
}
trace=$(read_recording_pin trace_sha256)
source_hash=$(read_recording_pin source_sha256)

tracebook record translate "$demo/commands.jsonl" --mapping "$mapping" \
  --expect-trace "$trace" --output "$work/orders.jsonl"
tracebook snapshot "$work/orders.jsonl" > "$work/reference.json"

tracebook record reconcile "$demo/commands.jsonl" "$demo/observed.json" \
  --mapping "$mapping" --actual-map "$demo/columns.json" \
  --anonymous-missing-owner --expect-source "$source_hash" \
  --expect-trace "$trace" --output "$work/observed.json"
tracebook diff "$work/reference.json" "$work/observed.json"
```

```text
Match across 4 price levels
Checked  depth, orders, priority, owners
Unchecked  fills, outcomes, intermediate_state
```

Add `--json` to the diff for coverage counts. It checks five shared orders,
five owners and one queue containing multiple shared orders. The empty
market `CCC` is preserved. The market `AAA` has two units remaining on
each bid at 100. Submitted quantities were five and three.

## See why queue order matters

In the same shell, switch those two equally sized bids in a copy of the
export. Keep the original command stream and both pins.

```bash
python - "$demo/observed.json" "$work/reversed.json" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_bytes())
bids = next(book["bids"] for book in data["book"]["books"] if book["symbol"] == "AAA")
bids[-2], bids[-1] = bids[-1], bids[-2]
Path(sys.argv[2]).write_text(json.dumps(data), encoding="utf-8")
PY

tracebook record reconcile "$demo/commands.jsonl" "$work/reversed.json" \
  --mapping "$mapping" --actual-map "$demo/columns.json" \
  --anonymous-missing-owner --expect-source "$source_hash" \
  --expect-trace "$trace" --output "$work/reversed-book.json"
tracebook diff "$work/reference.json" "$work/reversed-book.json"
```

The final command exits 1. Both sides still have four units at the price.
The first shared position changed from order 3 (`"0007"`) to order 4 (`"7"`).

```text
Different across 4 price levels
AAA BID @ 100
  expected 4, orders 2
  actual   4, orders 2
  shared position 1  3 -> 4
Checked  depth, orders, priority, owners
Unchecked  fills, outcomes, intermediate_state
```

## Bring your own capture and export

- Use the original [reviewed recording](recording.md) with `first_seen` on
  `order_id`, `owner` or both. The complete stream determines the numbers,
  including earlier canceled orders, rejected commands and unknown targets.
  Unselected IDs keep the recording's integer rules. For ordinary numeric
  exports use `diff` directly.
- `--input-format jsonl` (default), `csv` or `csv-semicolon` applies to the
  commands. The book uses [snapshot layouts](snapshots.md#use-files-from-your-own-engine)
  and `--actual-map`. Use a `.csv` file for comma-delimited orders, or JSON
  for flat rows, wrappers and bid/ask books. One input may be `-` for stdin.
  For a piped book, an initial `{` or `[` selects JSON after a possible BOM
  and whitespace. Otherwise the book is read as CSV.
- Supply individual resting orders with **original** IDs and **remaining**
  sizes. Rows within each price must be in native priority order. Aggregate
  depth and `price_keys` cannot identify a queue. Use `--symbol` to supply
  or verify a single market, including an empty flat export. Name every
  expected empty market in a multi-market book.
- Selected fields require the original strings, including significant zeros,
  case and Unicode spelling. A JSON number cannot substitute for a string.
  An unknown selected identifier or duplicate order within a market fails
  reconciliation. A known but stale order is retained so the diff can flag it.
  The translator never assigns new numbers from the export.
- For `first_seen` owners, verify how the exporter represents anonymity.
  `--anonymous-missing-owner` assigns anonymous `-1` to an absent JSON member
  or empty CSV cell. A mapped CSV column must exist. JSON null, empty
  strings and numeric `-1` fail for text owners. The string `"-1"` is a
  named participant. Without a text-owner policy an export may omit all
  owner data. Check the diff's `unchecked` list.
- For an indexed observation wrap the book as in the
  [example](../examples/recording/ids/open/observed.json). Include only
  `index` and `book` at the top level. The index must be an integer equal to
  the full command count, including any rejected commands. `index` is reserved for this outer JSON envelope.
  An unindexed export makes no checkpoint claim. The resolved file contains
  ordinary books without a protocol index. For a prefix, first check and
  replay the corresponding command prefix as its own recording.
- Failures exit 2 without publishing a partial result. Use a fresh path
  for `--output` or let the CLI stage the result for stdout. The command
  streams the recording once. Budget memory for the [two bounded ID
  tables](recording-identifiers.md#know-what-the-check-covers) and the
  observed book, which is loaded in full.

## What the pins establish

`--expect-trace` checks the ordered normalized replay bytes. Consistently
renaming an owner can leave that digest unchanged. Opt into
`record check --include-source-digest` and give `source_sha256` to
`reconcile --expect-source` to check the exact recording bytes as well.
Even line endings, quoting and a leading BOM affect the source digest.
Keep the same reviewed recording and export maps. Neither pin authenticates
the mapping files or proves which commands the engine processed.

No lookup table is written. Keep hashes, mappings and reports local when
sensitive. The projected book still exposes market names, prices, quantities,
relative priority and identity relationships. A final book match cannot
establish execution history or states between commands.

## Check a real native queue

The [optional test](../tests/test_recording_recon_native.py) uses the first
2,048 ANA commands from the [pinned PythonMatchingEngine session](recording-trials.md).
Prepare the trusted checkout and its runtime dependencies as described in
that trial, then run this command from the repository root.

```bash
TRACEBOOK_RECONCILE_CHECKOUT="$upstream" python -m pytest -q tests/test_recording_recon_native.py
```

The test verifies the source files, dispatches the prefix through the
native gateway and walks the engine's linked order queues to build a book
in memory. It exports the native integer UIDs as their decimal text and
uses remaining quantities. Separately it assigns numbers to gateway
arguments in dispatch order and replays them in the reference engine.

After 54 native fills the observed and reference books agreed on 82
resting orders across 20 price levels. One order was partially filled.
Seventeen queues had at least two shared IDs. Swapping two same-price
bids in the observation triggered a priority difference. This session
covers numeric UID spellings at a single checkpoint. Its export carries
no owner data. The UUID and owner checks above use synthetic inputs.
