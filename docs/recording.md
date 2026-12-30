# Turn recorded commands into a replay

Use `tracebook-conformance record` on a local capture of **incoming order commands**.
The default input is UTF-8 JSONL with one object per nonblank line. Select
`--input-format csv` for comma-delimited tables or `--input-format csv-semicolon`
for semicolon-delimited tables. The translator emits one
[normalized event](event-replay.md#event-schema) per command in source order.
It never calls your engine. An [adapter](conformance.md) still has to submit
those events to the engine and report its observations.

## See a replacement change FIFO priority

Run from the repository root with the checkout installed. The
[synthetic recording](../examples/recording/commands.jsonl) contains two bids
at the same price. Order 501 arrives before 502. A decrement preserves 501's
priority, then an amendment replaces it. The next sell order fills 502 first.

```bash
demo=examples/recording
work=$(mktemp -d)

tracebook-conformance record inspect "$demo/commands.jsonl" --output "$work/draft.json"
tracebook-conformance record check "$demo/commands.jsonl" \
  --mapping "$demo/reviewed.json" --expected "$demo/expected.jsonl"
tracebook-conformance record translate "$demo/commands.jsonl" \
  --mapping "$demo/reviewed.json" --output "$work/orders.jsonl" \
  --expect-trace sha256:f98ffefbb104b34147d2f28d2e99968b3aef5b79b29b4f614bb805ef86df2040

cmp "$work/orders.jsonl" "$demo/expected.jsonl"
tracebook-conformance run "$work/orders.jsonl" --candidate python3 examples/conformance_adapter.py
```

The check reports seven events, three new orders and a trace hash beginning
`sha256:f98ffefb`. The translation verifies that hash before publishing the
file. For your own capture pass the full `trace_sha256` from the check to
`--expect-trace`. It covers the ordered normalized commands. A change to an
unmapped field can leave the hash unchanged.

The example adapter wraps the reference engine. Its seven
matching comparisons exercise the protocol. To test a different engine,
supply its own candidate command.

To see a mapping error, edit a **copy** of the
[reviewed mapping](../examples/recording/reviewed.json). Change the `AMEND`
rule to `"op": "reduce"` with `"quantity_mode": "removed"`. Both rules are
structurally valid. With the changed rule, order 501 fills first and the later
cancellation fails. Running the check with the independent
[expected trace](../examples/recording/expected.jsonl) reports
`event 4: differs from expected fields op`.

## Migrate a command table

The [CSV export](../examples/recording/commands.csv) encodes the same orders
with column headers, numeric side codes, empty cells and a multiline comment.
Use the [CSV rules](../examples/recording/reviewed-csv.json) to check both
representations against the same expected trace.

```bash
demo=examples/recording
work=$(mktemp -d)

tracebook-conformance record inspect "$demo/commands.csv" --input-format csv \
  --mapping-only --output "$work/columns.json"
tracebook-conformance record check "$demo/commands.csv" --input-format csv \
  --mapping "$demo/reviewed-csv.json" --expected "$demo/expected.jsonl"
tracebook-conformance record translate - --input-format csv \
  --mapping "$demo/reviewed-csv.json" --output "$work/orders.jsonl" < "$demo/commands.csv"
cmp "$work/orders.jsonl" "$demo/expected.jsonl"
```

Specify the table format each time, even for a file named `orders.csv`.
The option applies to the native recording. `--expected` uses the normalized
replay loader and must point to a separate file. Output from `translate`
is always canonical JSONL.

**Check what the rows represent.** Each command needs a column identifying
the requested action. A table of resting bids and asks describes a book at
one point in time. Use `tracebook-conformance diff` for that comparison.
Fills, snapshots, heartbeats and outcomes cannot reconstruct the incoming
commands. If several columns could carry the action, inspect with an explicit
selector such as `--operation-field "/Message Type"`.

| Export issue | What to do |
| --- | --- |
| `Order ID` and `Client ID` both appear | Review the competing paths in `field_candidates`. Map the ID that stays stable across the lifecycle. |
| Numeric side or action codes | Write string keys such as `"01"` in `value` and `codes`. CSV cells always start as strings. Check `numeric_text` in each variant's field observations for changes in spelling. |
| Client IDs can be UUIDs or contain significant leading zeroes | Review [first-seen numbering](recording-identifiers.md) for exact text IDs across all operations. |
| A spreadsheet converted an ID to `1.0E+12` | Re-export the original digits. Numbering cannot recover a spelling lost in conversion. |
| Price is blank on a market order | Keep the column and set `"optional": true` on its binding. Every mapped header must exist. Empty cells count as `empty`, while whitespace and literal `null` are data. |
| Price uses grouping or a decimal comma | Export ungrouped decimal values with a dot. Specify the exact scale for ticks and lots. |
| A header contains `/` or `~` | Use a single escaped pointer. The literal column `order/id` is `/order~1id`. Nested JSON pointers do not address flat columns. |
| Repeated header or inconsistent width | Combine exports under one header and retain all delimiters, including trailing empty cells. Error locations count physical lines, including the header and quoted newlines. |

Use double quotes and UTF-8 with an optional leading BOM.
For a single-column header containing a delimiter or pipe, quote the
header or explicitly bind that column in a reviewed mapping.
Double a quote inside a quoted cell. Header names must be nonempty, printable,
unpadded and unique after Unicode compatibility normalization and case folding.
Lookups retain the exact original spelling. A single native column can have
different meanings across variants. Within one variant use a separate source
path for each mapped field.

For a real semicolon-delimited export, [reproduce the recording
trial](recording-trials.md). Use `--mode live` to compare normalized commands
with native gateway calls and fills from both matchers. The default run
checks frozen evidence without starting the upstream gateway.

## Review your own capture

1. Run `tracebook-conformance record inspect capture.jsonl`. Inspect the field
   names, value types, missing counts and candidate links under `observations`.
   Treat field names and operation labels as sensitive. Inspect both before
   sharing. Drafts list labels only after a selector is chosen. Ambiguous
   drafts leave `variants` empty.
2. If `operation_field` is null, select the command code explicitly. For a
   smaller editable draft, run the command below. Omit `--mapping-only` to keep
   the observations alongside the rules. They are informational and can be deleted.
3. Fill in each variant's `op`, source fields, conversions and applicable
   `quantity_mode`. Confirm the choices against your protocol and a small
   manually normalized trace. Set `reviewed` to the JSON boolean `true`.
4. Run `record check` before translating. Add `--expected fixture.jsonl` when
   checking the corresponding sample. The first changed field or length
   mismatch stops the check. Without an expected trace, a successful check
   establishes only that the commands could be translated.

```bash
tracebook-conformance record inspect capture.jsonl \
  --operation-field /header/action --mapping-only --output mapping.json
# Edit mapping.json and review the choices before continuing.
tracebook-conformance record check capture.jsonl --mapping mapping.json
tracebook-conformance record translate - --mapping mapping.json \
  --output orders.jsonl < capture.jsonl
```

### Mapping version 1

Use one variant per distinct `value` at `operation_field`. Integer `1` and
string `"1"` are different codes. Every event needs a `symbol`. Every
operation accepts `timestamp_ns`. Declare `order_type` on new orders even if
your protocol only supports limit orders.

| `op` | Additional fields | `quantity_mode` |
| --- | --- | --- |
| `new` | `order_id`, `side`, `order_type`, `quantity`, `price` unless market, optional `owner` | `initial` |
| `reduce` | `order_id`, `quantity` to remove while retaining queue position | `removed` |
| `replace` | `order_id` and at least one of `price` or `quantity`. Replacement loses priority. | `remaining` if quantity is mapped |
| `cancel` | `order_id` | Omit or set to null |
| `clear` | None | Omit or set to null |

A price-only replacement has no quantity mode. `order_id` is the stable,
positive replay ID throughout a replacement. Missing owners use the anonymous
sentinel `-1`, which disables same-owner prevention for those orders. Check
`anonymous_new_orders` and `events_without_timestamp` in the summary.

| Field binding | Effect |
| --- | --- |
| `"/order/id"` | Read a nested object field. Escape literal `/` as `~1` and `~` as `~0`. |
| `{"constant":"LIMIT"}` | Assign a known constant to `order_type`, `side`, `owner` or `symbol`. |
| `{"path":"/dir","codes":[["B","BUY"],["S","SELL"]]}` | Require a listed code for `side` or `order_type`. Without a table use exact `BUY`/`SELL` and `LIMIT`/`MARKET`/`IOC`/`FOK` names. |
| `{"path":"/lots","scale":"0.1"}` | Multiply `quantity`, `price` or `timestamp_ns` by a positive decimal string. The result for time must be integral nanoseconds. |
| `{"path":"/time","elapsed_since":"2024-02-29T00:00:00"}` | Convert a calendar timestamp to integral nanoseconds since a reviewed origin. |
| `{"path":"/px","optional":true}` | Allow an absent optional field. A present null fails. A non-market new order still requires a price. |

For calendar times use `YYYY-MM-DDTHH:MM:SS` or a space between date and time.
An optional fractional part carries up to nine digits. Either supply an
offset on both timestamps (`Z` or `±HH:MM`) or omit both to measure wall-clock
time. No machine timezone is applied. Use explicit offsets across daylight
saving transitions. Times before the origin, unknown offsets such as
`-00:00` and leap seconds fail. To get Unix nanoseconds for offset-bearing
input, choose `1970-01-01T00:00:00Z` as the origin. Use only one of
`elapsed_since`, `scale` or `codes` per field.

By default, integer strings must be unpadded. For UUIDs, text owners or
padded client IDs, add a reviewed top-level `identifiers` policy such as
`{"identifiers":{"order_id":"first_seen"}}`. Each selected field uses one
sequence across all variants and symbols. See [the worked example and
limits](recording-identifiers.md) before enabling it.

Quantities must be positive. Amounts must
round-trip through the replay format's float-to-decimal encoding. Translation
does no tick snapping or order matching. Calls can still be rejected by an
engine. The mapper does no implicit filtering or lifecycle validation.
Use a purpose-built normalizer for multi-command arrays or protocols that
require accumulating deltas. Snapshots, fills and heartbeats are outside
the incoming command format.

## Local data and limits

- Pass `-` for stdin. Output defaults to stdout. Use `--output` with a new path
  in an existing directory for exclusive file creation. CLI translation stages
  a private result until the last row validates. Allow temporary space for the
  full normalized trace. The shell can truncate files before a command runs
  when using `>`.
- Unknown codes, duplicate JSON keys and invalid bindings fail the command.
  Native errors include a physical line or mapping location. Check failures
  against an expected fixture use one-based event numbers. Diagnostics go to
  stderr with CLI exit status 2.
- The tool reads up to 1 MiB per native line or logical CSV row and 8 MiB per
  mapping file. CSV allows up to 512 columns and respects the Python CSV field
  size limit. Inspection allows 512 paths, 128 variants and 4,096 variant/field pairs.
  Paths allow 16 object keys and 512 printable characters. Codes allow 64
  printable characters or 32 integer digits. Native JSON integers allow 64
  digits and decimal literals allow 128 characters.
- For long comparisons, use `.jsonl`, `.ndjson` or `.csv` for the independent
  `--expected` fixture. These formats stream one normalized record at a time.
  Memory depends on record size and any first-seen ID tables. A `.json`
  fixture still loads a whole
  document. A successful check reads both inputs through the end.
- A check stops at the first error it encounters. For example, a mismatch at
  event 1 can now surface before a malformed event later in the fixture.
  Correct the reported error and repeat to check the rest. Malformed
  fixtures produce a generic diagnostic to keep raw fields private.
- Python callers can import `propose_mapping`, `validate_mapping`,
  `check_recording`, `translate_recording` and `RecordingError` from
  `tracebook.recording`. Pass a path or a binary stream as the source, and a
  decoded mapping dictionary for review or translation. All four functions
  accept `input_format="csv"` and `input_format="csv-semicolon"`. Reopen or
  rewind a consumed stream. The Python iterator yields `MarketEvent` objects
  lazily, so a later error can follow earlier valid events.

To compare from Python, use `iter_market_events` for a normalized fixture and
close it on early exit. The caller owns streams passed to `check_recording`.

```python
import json
from contextlib import closing
from pathlib import Path

from tracebook.events import iter_market_events
from tracebook.recording import check_recording

demo = Path("examples/recording")
mapping = json.loads((demo / "reviewed.json").read_bytes())
with closing(iter_market_events(demo / "expected.jsonl")) as expected:
    report = check_recording(demo / "commands.jsonl", mapping, expected=expected)
print(report["events"], report["trace_sha256"])
```
