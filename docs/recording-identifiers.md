# Replay UUIDs and text client IDs

Use this mapping when the same exact string identifies an order across
incoming commands. It also works for text participant IDs. Choose it only
if equality is what matters. The translator preserves the references within
a recording and discards the original spellings from the normalized events.

When your output still uses native IDs, [reconcile a final book](recording-reconciliation.md)
against the complete recording. A canceled order can take the first
number even though it disappears from the final export. Numbering the
survivors again would compare different orders.

## Try a complete order lifecycle

The [synthetic commands](../examples/recording/ids/commands.jsonl) submit the
same UUID on two symbols, amend a padded client ID and cross the book with
an unpadded ID. Run from the repository root with Tracebook installed.

```bash
demo=examples/recording/ids
work=$(mktemp -d)
tracebook record check "$demo/commands.jsonl" --mapping "$demo/reviewed.json" \
  --expected "$demo/expected.jsonl" --output "$work/check.json"
cat "$work/check.json"
tracebook record translate "$demo/commands.csv" --input-format csv \
  --mapping "$demo/reviewed.json" --output "$work/orders.jsonl" \
  --expect-trace sha256:3c9aa0cfcc293531b2e8fc1fe3a8254668c3affda4b8d5d82c533d99872b165a
cmp "$work/orders.jsonl" "$demo/expected.jsonl"
```

The two captures yield the same ten events. The report counts three distinct
order IDs and two owners. One new order is anonymous. At event six the seller
`"7"` gets ID 3. It fills three units against the UUID (1) and two against
`"0007"` (2). After a clear, the next `"0007"` retains ID 2.

To carry that review into a starter, use the same source and fixture.

```bash
tracebook scaffold python "$work/adapter" --from-recording "$demo/commands.csv" \
  --recording-format csv --reviewed-map "$demo/reviewed.json" \
  --expected "$demo/expected.jsonl"
cmp "$work/adapter/mapping.json" "$demo/reviewed.json"
cmp "$work/adapter/recording-check.json" "$work/check.json"
```

## Choose a policy for the whole recording

Add `identifiers` at the top level of a [reviewed mapping](../examples/recording/ids/reviewed.json).
Keep only the keys you intend to renumber. Omit the object to keep numeric IDs.

```json
{
  "identifiers": {
    "order_id": "first_seen",
    "owner": "first_seen"
  }
}
```

- `record inspect` may suggest paths but never turns on this policy. Verify
  that `/clientOrderId` and `/target`, for example, carry the same kind of ID.
  Select a source path for every required reference. Constants and the
  operation selector cannot supply a selected ID.
- Each selected field gets a separate sequence starting at 1 across every
  variant and symbol. First occurrence wins, including a cancel or reduction
  before submission. Repeated references keep the same number after fills,
  cancellation or clear. Replay handles duplicate orders and unknown targets.
  An order number can be active on two symbols at once.
- Every mapped occurrence must be text. JSON numbers, nulls and booleans
  fail. CSV cells are strings even without quotes. Equality uses decoded text
  exactly, preserving case, leading zeroes and Unicode composition. IDs must
  be printable, nonempty, free of surrounding whitespace and at most 256
  UTF-8 bytes. The translator never trims or truncates them.
- For an anonymous order omit the owner binding or use a missing optional
  path, including an empty optional CSV cell. These yield `-1`. With
  `first_seen` the string `"-1"` identifies a real participant. Check
  `anonymous_new_orders` before using same-owner prevention.
- Each call to `check_recording` or `translate_recording` starts fresh.
  Preserve source order across the complete capture. Splitting, adding a
  prefix or reordering can change the numbers. Use an external mapping for
  IDs scoped by a client or session, cross-file joins, changing IDs on
  replace, mixtures of text and numbers, or consumers needing original IDs.

## Know what the check covers

Use a separate [normalized fixture](../examples/recording/ids/expected.jsonl)
with independently assigned numbers. A changed final cancel target in the
example fails at event 10, field `order_id`. Consistently renaming every
occurrence of one token to an unused spelling preserves the same normalized
events and `trace_sha256`. Keep the original capture separately if the
literal identifiers matter.

The check adds only `mode` and `distinct` per selected field. No lookup table
is written. The normalized trace still reveals identity relationships,
symbols, amounts and timing. Drafts contain field names and operation codes.
Only use an operation code as the selector. Review the full mapping before
sharing it or copying it into a project.

Each field accepts up to 500,000 distinct tokens, or 1,000,000 total with
both fields selected. Memory grows with the count and length of unique IDs.
At capacity the translator still accepts known IDs. A new token beyond the
limit fails at its source line. The CLI withholds partial output. A Python
iterator may already have yielded earlier commands.

## Check against native dispatches

The [two pinned PythonMatchingEngine sessions](recording-trials.md) contain
incoming commands with numeric UIDs in semicolon-delimited CSV. These UID
spellings correspond one-to-one with the numeric gateway arguments. To run
the optional comparison, first prepare the trusted checkout and dependencies
described in the trial and set `upstream` to its directory.

```bash
TRACEBOOK_ID_TRIAL_CHECKOUT="$upstream" python -m pytest -q tests/test_recording_id_sessions.py
```

The [test](../tests/test_recording_id_sessions.py) independently ranks UIDs
observed at the native gateway, checks every normalized command and applies
that ranking to the native fills. Across 302,176 commands, all 13,808 ordered
fills matched the replay. Both books ended empty. These sessions test order
references. UUIDs, padded strings and same-owner prevention are covered by
synthetic controls.

| Session | Commands | Distinct IDs | Numeric time | First-seen time | Numeric RSS | First-seen RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ANA | 27,056 | 13,604 | 0.277 s | 0.280 s | 30.4 MiB | 32.5 MiB |
| SAN | 275,120 | 145,021 | 2.305 s | 2.346 s | 30.5 MiB | 51.4 MiB |

Measurements used CPython 3.12.10 on macOS arm64. For each session we ran
`record check` with the [reviewed rules](../integrations/recording_trials/sessions.py)
and again with `"identifiers":{"order_id":"first_seen"}` added. The table shows
median wall time and maximum peak RSS across three fresh processes per mode,
alternating which mode ran first. We used `PYTHONPATH=src` and
`/usr/bin/time -l python -S -m tracebook.conformance.cli record check`
with the source path, `--input-format csv-semicolon` and `--mapping`.
Times include startup and reporting. Native comparison, `--expected` and
engine replay ran separately.

A separate CSV stdin run used 500,000 synthetic new orders, each with a
unique 36-byte UUID-shaped order ID and a unique 36-byte owner token, then
a cancel of the first order. The checker reported 500,001 events at 216 MiB
peak RSS. Longer tokens can require more memory. These local measurements
do not set a performance requirement.
