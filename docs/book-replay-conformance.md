# L3 Book-Replay Conformance

`l3-book-replay-v1` is a separate conformance surface for deterministic L3
order-book mirrors. It exists for libraries that ingest exogenous market data
and answer depth or simulated-fill questions but do not cross submitted orders
against one another.

It is deliberately outside `tracebook.conformance` protocol v1. A successful
book-replay report says nothing about FIFO venue matching, IOC/FOK behavior,
self-trade prevention, trade identity, or candidate order lifecycle.

## Profile Semantics

Every JSONL record has an `op` and `symbol`. Numbers are normalized into finite,
positive, non-exponent decimal strings. The runner preserves the precision of
unquoted JSON decimals and rejects duplicate keys, non-finite numbers and
symbols with invalid Unicode. To bound fixed-point expansion, the absolute
adjusted exponent of a nonzero price or quantity may be at most 1,000,000.

### Add

```json
{"op":"add","symbol":"TEST","order_id":1,"side":"BUY","price":"100","quantity":"2"}
```

The order is appended at its price level. An active ID can occur only once per
symbol; a duplicate is rejected as `DUPLICATE_ORDER_ID`.

### Update

```json
{"op":"update","symbol":"TEST","order_id":1,"side":"BUY","price":"100","quantity":"4"}
```

An update at the existing side and price replaces quantity in place, including
an increase, and retains queue priority. A side or price change removes the old
entry and appends it at the destination level. An unknown ID is rejected as
`ORDER_NOT_ACTIVE`.

### Delete

```json
{"op":"delete","symbol":"TEST","order_id":1}
```

Deletion is keyed by active source order ID. An unknown ID is rejected as
`ORDER_NOT_ACTIVE`.

### Probe

```json
{"op":"probe","symbol":"TEST","side":"SELL","price":"99","quantity":"8"}
```

`side` is the hypothetical aggressive side. A buy walks asks from low to high;
a sell walks bids from high to low. The walk stops outside the limit price,
visits orders FIFO within a level, and returns ordered `{price, quantity}` fill
segments. A probe never mutates state.

This is execution *simulation against mirrored liquidity*. It is not an order
submission and creates no trade IDs, positions, accounts, or order events.

## Observable State

After every event, an adapter returns:

- normalized applied/rejected outcome;
- ordered simulated fills, if any;
- mirrored order count; and
- SHA-256 of the canonical full snapshot.

Snapshots contain symbols in lexical order, bids in descending price order,
asks in ascending price order, and orders FIFO within each level. The runner
requests the full snapshot when a state hash differs so the report localizes
the first order or queue-position mismatch. It also checks the final
snapshot after a matching trace, including an empty one.

For a full snapshot check at each matching event, add `--verify-snapshots`
to `run`, `campaign` or `minimize`. This catches transient inconsistencies between
reported hashes and snapshots, with one extra round trip per intermediate
event. A hash or count that disagrees with the adapter's own snapshot is a
protocol failure. The option also applies to every reduction trial.
Reports record `verify_snapshots: true` when enabled. The equivalent Python
keyword is `verify_snapshots=True`.

Reports use `artifact_type = "tracebook.book-replay.report"`. The wire handshake
uses `protocol = "tracebook.book-replay"`, version `1`. Neither identity is an
alias for `tracebook.conformance`. Both peers require JSON integers for protocol
versions, event indexes and completion counts. Snapshot responses always
include a state object with a books array, even for an empty replay. The
adapter must finish with one complete response and exit successfully. Send
diagnostics to stderr. The runner closes stdin after completion and rejects
any further output on stdout. The runner accepts up to 16 MiB per stdout
frame in UTF-8, excluding the terminating newline. Larger frames fail the
protocol check even if the adapter never finishes the line.

## Run It

For the commands and snapshot options in this guide, install the current
checkout in a fresh Python 3.10–3.13 environment. Run these commands from
the repository root and record the checkout and adapter revisions with each
report. For a wheel installation, also record the wheel hash.

```bash
python -m pip install .
python -m tracebook.book_replay sample /tmp/tracebook-book-replay
```

Inspect the first buy probe offline. Event 8 of the sample fills 1.5 and
2.5 at 101, then 1 at 102. Compare the state hashes at events 7 and 8 to
confirm that the probe leaves both queues unchanged.

```bash
python -m tracebook.book_replay inspect \
  /tmp/tracebook-book-replay/l3-book-replay-v1.jsonl --at-event 8
```

Use `--at-event 0` for the initial book or omit the option for the final
state. The runner validates the whole file. Its `tracebook.book-replay.inspection`
JSON includes the whole-trace digest, prefix digest, operation and rejection
counts, prefix coverage, selected observation and reference queues.
Add `--explain` to see the selected order's one-based queue position
within its price level before and after a delta. For a probe, the explanation
lists each resting order, available and filled quantities, the unfilled
remainder and whether the walk filled, reached the limit or exhausted depth.
An inspection makes no claim about a candidate. Save it with `--output`.

Run an external adapter:

```bash
python -m tracebook.book_replay run \
  /tmp/tracebook-book-replay/l3-book-replay-v1.jsonl \
  --output /tmp/book-replay-report.json \
  --candidate-cmd './book-adapter --tracebook-book-replay-stdio'
```

Exit `0` means semantic agreement, `1` means the first semantic divergence was
recorded, and `2` means input, process, or protocol failure. With a report
file, stderr identifies the first differing event and field. Omit `--output`
on `run` or `minimize` to receive one JSON document on stdout. The path to
the reduced events is printed on stderr for `minimize`.

File outputs must be new paths. Existing files, directories, and symlinks are
refused with exit `2`; input/output aliases and outputs nested inside one
another are also refused. All requested destinations are reserved before the
candidate starts, including a campaign's optional reduced trace even when the
campaign ultimately passes. A passing campaign leaves no reduced-trace file.

Reports and traces are staged completely before atomic publication without
overwriting another writer's file. When producing a pair, the reduced trace is
published first and the report last; a caught publication failure rolls back
files created by that attempt. These are individual file commits, not a
filesystem-wide transaction: abrupt process termination can leave a complete
trace without its report. Only use the pair after the command completes.
Sibling `.NAME.tracebook-in-progress` reservations and `.tracebook-stage-*`
private staging directories are removed on normal completion, with cleanup attempted on
handled errors. Filesystem cleanup failures or competing replacements can
leave sidecars. After a forced stop or cleanup failure, retain the artifacts
and use fresh output names for a new invocation; do not remove a live process's
reservations.

If the first metadata read after creating a staging directory fails, the
command exits `2` before starting a candidate. It explicitly reports that
ownership could not be verified, automatic directory cleanup was skipped, and
the original path of possible staging residue. That entry is left untouched:
it may be the empty directory from this attempt, a competing replacement, or
already moved/deleted. Owned lock cleanup is still attempted and opened
descriptors are closed. This is a reported cleanup limitation, not a guarantee
that every failed setup leaves no sidecars.

For recovery, first ensure no process is using the output directory. Inspect
the reported path and any parent-directory moves; the diagnostic is not proof
of ownership. Remove only an empty directory independently confirmed to belong
to the failed attempt, using non-recursive removal. Leave uncertain entries,
symlinks, other writers' data, and nonempty directories untouched, and use fresh
output names. Do not run a blanket cleanup of `.tracebook-stage-*` paths.

Staged payloads live in owner-only, read-only directories and publication uses
the open directory descriptor, so replacing a staging directory's parent entry
cannot substitute another payload. Published files are owner-readable. This
protects against ordinary concurrent file writers, not privileged processes or
same-user code deliberately changing permissions or writing through an already
open descriptor. Use a trusted output directory; these filesystem guards are
not a sandbox for hostile code running as your user.

## Compare mirror revisions

Pass `--control-cmd` to `run` to evaluate a baseline and a candidate
independently against the same reference trace. The comparison stores both
reports. The verdict distinguishes a regression, resolution, matching first
failures, different failures and agreement by both mirrors. Exit code 0
means the candidate conforms, 1 means it diverges, and 2 means either
session had an operational failure. An operational failure takes precedence.

For `minimize --control-cmd`, the candidate must show a semantic failure
and the control must pass both the complete input and its failing prefix.
Only trials preserving the candidate failure and passing the control can
replace the reduction. The report records both control runs on the source
and reduced inputs and the total `control_runs`. The candidate budget counts
candidate sessions. A control protocol failure or metadata change aborts.

## Recheck a saved failure

Use `recheck REPORT --events ORIGINAL.jsonl --candidate-cmd './new-mirror'`
to run a fresh session using the recorded snapshot policy. Supply the input
explicitly. The runner ignores paths and commands inside a report. It checks
the normalized digest, trigger and reference field before starting a mirror.
The result includes the saved and current reports. Exit codes are 0 for
resolution, 1 for a reproduced or changed semantic failure, and 2 for an
operational failure or invalid evidence. A reproduction requires the same
event index, trigger, field, mismatch kind and observed values.

For a saved comparison, the verdict must be `regression`. Supply
`--control-cmd` to check the baseline again. A fresh baseline must pass
and match any recorded control metadata. Without this option a prior control
is labeled `recorded_only`. Use `--require-same-engine` for a reproduction
check pinned to the saved candidate metadata. Identity failures return 2.
Engine metadata is self-reported. Record build identifiers separately.

Use `--repeat 3` to start up to three independent sessions per supplied
mirror. Every current report must match the first, including engine metadata,
first divergence and final hash. On a mismatch the verdict is `unstable`
with exit 2. The artifact preserves both reports and the first differing path.
An operational error ends the check early.

With `--audit-deletions`, a reproduced failure triggers one fresh trial
per event except the trigger, including any unexamined suffix. A trial
preserves the failure only at the original trigger's adjusted index and
with a passing control when supplied. Paired evidence requires a fresh
control for this audit. Read `deletion_audit.one_minimal` and the individual
trial reports to see which source positions are removable. An incomplete
audit fails with exit 2. A reproduced failure still returns 1 regardless
of minimality. Repetition applies to the full sessions before the audit.

For a minimization report, supply the original trace to `--events`.
The runner reconstructs the reduced input from the retained positions
and checks both digests, the trigger, engine metadata, snapshot policy
and saved control results. This checks internal consistency. It cannot
authenticate the author or prove that a historical session took place.

For a failed v1 campaign, omit `--events`. The runner regenerates the
failing prefix from the campaign seed and trace index, checks both IDs and
the embedded reduction, then replays the reduced trace. This checks the
failure evidence only. Earlier traces and the unexamined suffix stay outside
the recheck.

To keep the regression as a standalone test case, extract the replay input
and corresponding report offline. A paired input retains its control report.
The new JSONL file uses the normalized bytes that produced the trace digest.

```bash
python -m tracebook.book_replay extract campaign.json \
  --events-output regression.jsonl --output regression.json
python -m tracebook.book_replay recheck regression.json \
  --events regression.jsonl --candidate-cmd './new-mirror'
```

For a standalone minimization, add `--events original.jsonl` to the extract
command. A successful export exits 0. It does not launch a candidate.

## Walkthrough with two probe bugs and a fix

The [example revisions](../examples/book_replay_revisions.py) use the same
reference book. Only their conversion of probe fills differs. From the
checkout, create a fresh output directory and compare the baseline with
a revision that keeps only the first fill at each price. The reduction
exits 1 because it found the expected failure.

```bash
work=$(mktemp -d)
mirror='python examples/book_replay_revisions.py'
python -m tracebook.book_replay sample "$work"
trace="$work/l3-book-replay-v1.jsonl"
python -m tracebook.book_replay minimize "$trace" \
  --control-cmd "$mirror baseline" --candidate-cmd "$mirror first-per-price" \
  --events-output "$work/regression.jsonl" --output "$work/evidence.json"
python -m tracebook.book_replay inspect "$work/regression.jsonl" --explain
```

The reduction keeps source events 5 through 8. At price 101, orders 10 and
11 provide 1.5 and 2.5 units. Order 12 supplies the last unit at 102.
Dropping order 11 moves price 102 to the second segment. The first differing
field is `$.observation.fills[1].price`. Check that failure twice, then
try removing each of the three setup events.

```bash
python -m tracebook.book_replay recheck "$work/evidence.json" --events "$trace" \
  --control-cmd "$mirror baseline" --candidate-cmd "$mirror first-per-price" \
  --repeat 2 --audit-deletions --output "$work/audit.json"
python -m tracebook.book_replay recheck "$work/evidence.json" --events "$trace" \
  --control-cmd "$mirror baseline" --candidate-cmd "$mirror skip-first"
python -m tracebook.book_replay recheck "$work/evidence.json" --events "$trace" \
  --control-cmd "$mirror baseline" --candidate-cmd "$mirror fixed"
```

| Revision | First observed result | Verdict | Exit |
| --- | --- | --- | --- |
| first-per-price | Second price is 102 | reproduced | 1 |
| skip-first | First quantity is 2.5 | changed_failure | 1 |
| fixed | All three segments match | resolved | 0 |

All three setup deletions lose the original difference. Resolution here
covers the four-event regression. Run the full source and a campaign against
the corrected mirror to check its broader behavior.

## Generated Campaigns And Reduction

The v1 generator uses a specified SplitMix64 stream rather than Python's
runtime PRNG. Each trace draws its prefix from an 18-event semantic scaffold;
at 18 events or longer it reaches all 11 declared capabilities, then continues
with state-aware generated adds, updates, deletes, and probes. Candidate
behavior never feeds back into event generation.

Coverage combines capabilities reached in individual compared prefixes. The
multiple-symbol test needs two symbols in one replay session. FIFO and
multi-level depth require orders present together on the same side of one
symbol, including orders moved by updates. Each trace starts with an empty book.
Use `inspect --explain` and read `prefix.first_coverage_events` to find the
first event that reaches each capability. Pass its index to `--at-event`
to inspect the exact queue or probe that exercised it.

Run a deterministic campaign:

```bash
python -m tracebook.book_replay campaign \
  --output /tmp/book-replay-campaign.json \
  --reduced-events-output /tmp/book-replay-reduced.jsonl \
  --seed 20260831 \
  --traces 25 \
  --events-per-trace 100 \
  --candidate-cmd './book-adapter --tracebook-book-replay-stdio'
```

Add `--control-cmd` to require a passing control for every full campaign
trace and every accepted reduction. Each trace then includes its complete
control report. A failing or changing control stops the campaign with exit
code 2 and no regression artifact. The campaign ID identifies generated
inputs and stays the same across controls.

The runner stops at the first divergence and automatically delta-debugs its
compared prefix. For a semantic divergence, each accepted reduction keeps the
triggering operation, field, and observed values. A different failure when the
campaign reruns the prefix aborts the reduction before deletion trials.
Protocol failures must preserve the reported evidence and triggering event.
An unconditional shutdown failure can reduce to an empty trace.

For a semantic failure, `one_minimal` means that no single deletion that
keeps the final triggering event reproduces the same failure. The minimizer
leaves that event in place when considering reductions. If the run budget
expires before this check finishes, `one_minimal` remains false.

Campaign artifacts include the candidate run count, generator version,
campaign ID, per-trace seeds and hashes, capability coverage, original
evidence, minimized evidence, and a stable failure ID.

To recreate the second trace from the example campaign, use the one-based
index and original event count. The expected digest is optional. A mismatch
returns exit code 2 and leaves the destination absent.

```bash
python -m tracebook.book_replay generate \
  --campaign-seed 20260831 --trace-index 2 --events 100 \
  --expect-sha256 53d219d02d7320890e2ef2a9125df621e924f09db4e7f07772d30de66b792cf6 \
  --output /tmp/campaign-trace-2.jsonl
```

The equivalent direct seed is `--trace-seed 10644828502866079881`. Use it
in place of both campaign options. The resulting canonical UTF-8 JSONL file
has the same SHA-256 as the report's full trace. To reproduce just a failed
prefix, use its event count and prefix digest together.

An already captured divergent trace can be minimized directly:

```bash
python -m tracebook.book_replay minimize trace.jsonl \
  --events-output /tmp/reduced.jsonl \
  --output /tmp/minimization.json \
  --candidate-cmd './book-adapter --tracebook-book-replay-stdio'
```

`campaign` artifacts use `artifact_type = "tracebook.book-replay.campaign"`;
standalone reductions use
`artifact_type = "tracebook.book-replay.minimization"`.
The reduction's `original_report` preserves the input digest, event count
and first divergence. Read `retained_event_indexes` in order to map each
reduced event to its one-based position in the source trace. Blank lines do
not count. In a campaign the source is the compared prefix.

Python adapters can use the server helper:

```python
from tracebook.book_replay import serve_book_replay_stdio

raise SystemExit(serve_book_replay_stdio(MyBookAdapter))
```

The complete reference-backed example is
[`examples/book_replay_adapter.py`](../examples/book_replay_adapter.py).

## NautilusTrader Boundary Proof

The maintained optional adapter targets NautilusTrader's native Rust-backed
`L3_MBO` book and direct `simulate_fills(BookOrder)` Python binding. It passes
all 17 bundled events and a pinned 2,500-event generated campaign at the
`2.0.0rc3` release candidate. See the
[`integrations/nautilus_trader`](../integrations/nautilus_trader) proof,
provenance, exact command, and LGPL distribution warning.

NautilusTrader's broader backtest matching engine remains out of scope here.
That engine fills candidate orders against book state supplied by market data;
it does not turn this delta profile into a submitted-order CLOB.
