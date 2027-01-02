# Matching-Engine Conformance

For complete maintained adapters, start with the native Rust
[`orderbook-rs` integration](../integrations/orderbook_rs/README.md) and the
profile-scoped [`gocronx/matcher` integration](../integrations/gocronx_matcher/README.md),
then see the narrower
[PythonMatchingEngine integration](../integrations/python_matching_engine/README.md).
To make conformance a pull-request gate, use the
[copy-paste GitHub Actions workflow](ci.md).

Candidate commands execute with the caller's operating-system permissions.
Protocol timeouts bound waiting and clean up stalled processes; they are not a
sandbox. Run untrusted engines inside an appropriately isolated container or VM.

Tracebook can run one normalized order-event trace through its inspectable
reference engine and an external candidate, compare every observable result,
stop at the first disagreement, and reduce that failure to a smaller trace.
The candidate may be written in any language that can read and write one JSON
object per line.

## Share an event replay

If upgrading an environment with the legacy 0.5.x simulator, first run
`python -m pip uninstall -y tracebook-sim`.

Install `tracebook-conformance==1.1.0` from PyPI. Add
`--markdown-output` to a single-trace run to capture a replay for a GitHub
issue or code review.

```bash
tracebook-conformance run reduced.jsonl --output comparison.json \
  --markdown-output replay.md --candidate ./my-engine --tracebook-stdio
```

The report opens on the last compared event and retains up to eight events
leading to the verdict. Each event shows the input, both outcomes, resting
order counts and fills in execution order. The trace hash and matching
configuration identify the run. Exit codes are the same as for `run`: 0 for
agreement, 1 for a semantic difference and 2 for an operational error. The
[historical Rust replay](case-studies/issue-88/affected.md) shows the format.

## Quick Start

Copy bundled suite v2, the current default synthetic suite, and run the example
adapter:

```bash
tracebook-conformance sample /tmp/tracebook-conformance-v2 --suite-version v2

tracebook-conformance suite \
  /tmp/tracebook-conformance-v2 \
  --output /tmp/conformance-suite.json \
  --candidate python examples/conformance_adapter.py
```

Use `--candidate-cmd './adapter --flag value'` when Tracebook options follow the
candidate command. The legacy `--candidate ./adapter --flag value` form remains
available, but it must be last because every remaining argument belongs to the
candidate process. A conformant suite exits `0`; a semantic divergence exits
`1`; an invalid trace, manifest, command, or protocol exits `2`.

The 17-line Python example wraps Tracebook's own reference adapter and
demonstrates protocol framing only. It is not representative of native
integration effort: candidate adapters also have to map lifecycle operations,
numeric representations, trades, source IDs, and priority-ordered snapshots.
See the measured [design-partner study](qualification-design-partners.md) and
the maintained integrations linked above before estimating an onboarding.

Run one normalized CSV, JSON, JSONL, or NDJSON trace:

```bash
tracebook-conformance run events.jsonl \
  --algorithm fifo \
  --tick-size 0.01 \
  --self-trade-policy NONE \
  --output conformance-report.json \
  --candidate ./my-engine-adapter --config adapter.toml
```

Reduce a divergence while preserving event order:

```bash
tracebook-conformance minimize events.jsonl \
  --events-output minimal.jsonl \
  --output minimization-report.json \
  --max-runs 100 \
  --candidate ./my-engine-adapter
```

The minimizer truncates events after the first failure. For a mismatch between
trade order IDs, it first tries the lifecycles of the two disputed orders, their
direct counterparties in the reference trades, and the triggering order. This
trial keeps symbol clears and must reproduce the same triggering event, ID
field and pair of IDs. If it does, delta debugging starts from that subsequence.
Otherwise it starts from the original failing prefix. Every subsequent
deletion must reproduce that order-ID mismatch on the same occurrence of the
triggering event, even when two input events have identical values. The fill's
position in the event's trade list can shift when earlier fills disappear.
For other execution differences and order rejections, a reduction must keep
the triggering occurrence, the differing field, and its reference and candidate
values. A price or quantity error on a FIFO probe is reported as execution drift.
The initial comparison and every candidate trial count toward the same budget
(100 by default). The report sets `one_minimal` only after every individual
deletion in the final round stops reproducing the target failure. If `--max-runs`
stops the search first, `budget_exhausted` is true and no minimality claim is
made. Every fresh candidate process must report the same engine metadata as the
initial failing run; a binary or adapter identity change aborts minimization.
When reducing a semantic divergence, a later timeout, malformed response,
snapshot failure, or other protocol divergence aborts with exit `2` instead of
being treated as a harmless non-reproducing subset.

### Compare against a passing control

Add `--control-cmd ./fixed-adapter` before
`--candidate` in the minimization command. Both commands run with the same
matching configuration. The control must pass on the original trace and
the failing prefix, including its final snapshot. If either fails, the
command exits with code 2. The candidate must have a semantic divergence.

For each deletion that preserves the target signature, the reducer starts
a fresh control. Any semantic disagreement vetoes that deletion. Adapter
errors and metadata changes on either side abort the operation. Use pinned
binaries because stable metadata alone cannot guarantee binary identity.

`--max-runs` still counts candidate runs. There is at most one control run
per candidate run plus one for a shortened prefix. The optional `control`
object records `runs`, `rejected_trials`, and passing `original` and `reduced`
reports. The reduced control and candidate reports share a trace hash.
`one_minimal` now means every single deletion loses the signature or the
passing control. This preserves a revision difference, without proving
causality or global minimality.

To capture both sides for review from a checkout, use a new output directory.

```sh
tracebook-conformance investigate events.jsonl --output-dir review \
  --self-trade-policy CANCEL_RESTING --control-cmd ./fixed-adapter \
  --candidate ./affected-adapter
```

The command saves normalized input and reduced JSONL files, the paired
report, an independent rerun receipt, and two fresh JSON and Markdown
captures. It checks those captures against the reduced reports. The
candidate budget applies separately to minimization and verification.
Deletion checks run when the reduced length fits that budget. An absent
`deletion_audit` means the additional check was skipped. Only use a completed
directory from a successful command. It can contain sensitive order data.
Publishing the bundle requires an exclusive directory rename on Linux
or macOS. A competing output remains untouched.

To check a saved report, supply the original and reduced files and both
executables from a trusted checkout.

```sh
tracebook-conformance verify-reduction events.jsonl reduced.jsonl proof.json \
  --control-cmd ./fixed-adapter --candidate ./affected-adapter
```

The verifier checks both input hashes before launching either adapter and
repeats the reduction with the recorded settings. It compares the freshly
derived report field by field, ignoring the local source filename. A
different engine version or veto count will change the result. Exit 0
means the report matched, exit 1 identifies the first changed field, and
exit 2 indicates invalid inputs or a reduction that cannot be run. The
saved candidate budget cannot exceed `--max-runs` (default 100). The
report never supplies executable commands.

Add `--audit-deletions` to try every single deletion from a verified reduction
against both engines. This costs one extra run per side per event, bounded
separately by `--max-runs`. The audit lists 1-based removed event positions,
new trace hashes and differences for which exactly one build passes. The
`failing_side` field identifies the candidate or control. A deletion can
change the failure class or reverse which build fails, so the audit reports
this result separately from reproduction of the original failure.

[Run the historical Go and Rust benchmark](../integrations/regression_pairs/README.md).

Replay a corpus reproducer and verify its exact stored divergence:

```bash
tracebook-conformance reproduce \
  .tracebook/corpus/failure-bc8b19d3e0e3441a98db/reduced.jsonl \
  --output reproduction.json \
  --junit-output reproduction.xml \
  --candidate-cmd './my-engine-adapter --tracebook-stdio'
```

When `failure.json` is beside the trace, `reproduce` loads its config and
requires the same failure class, event, structural path, reference value, and
candidate value. It exits `0` only for that exact reproduction and exits `1`
when the trace conforms or fails differently. Without metadata it accepts any
semantic divergence, which is useful for older minimized traces. Adapter,
protocol, snapshot, and shutdown failures never count as a reproduction and
exit `2`.

## Profile Qualification

`qualify` is the shortest path from an adapter command to a reviewable contract
result:

```bash
tracebook-conformance qualify \
  --profile fifo-limit-v1 \
  --seed 42 \
  --traces 25 \
  --events-per-trace 200 \
  --candidate-cmd './my-engine-adapter --tracebook-stdio' \
  --output-dir .tracebook/qualification
```

Qualification selection contract version 1 runs fixed cases selected only from
the declared profile, then runs the generated campaign and requires complete
candidate-independent semantic coverage. It uses bundled suite v2 by default;
the qualification selection version, bundled suite version, and manifest
schema version are distinct boundaries. It does not fail a FIFO engine for
pro-rata or self-trade-prevention behavior it did not claim.

| Profile | Fixed cases selected by qualification contract v1 |
| --- | --- |
| `fifo-limit-v1` | `fifo-lifecycle`, `tick-grid`, `deep-cancellation` |
| `fifo-decimal-v1` | The same cases as `fifo-limit-v1` |
| `fifo-full-v1` | The limit cases plus `order-instructions` and `multi-symbol` |
| `fifo-partial-fill-v1` | The limit cases; the generated campaign supplies the distinct continuation probe |

The output directory is reserved before the candidate starts. It contains
`qualification.json`, `qualification.xml`, the selected `suite.json`, the full
`campaign.json`, and any ordinary campaign failure and reduced-trace artifacts.
Exit `0` means every selected fixed case and generated trace agreed and every
declared capability had reference evidence. Exit `1` means semantic drift or
incomplete semantic coverage. Exit `2` means the run itself was invalid.

Qualification is strong, reproducible evidence for one versioned profile. It is
not exchange certification and does not imply support for unselected suite
cases. Selection version 1 is part of the artifact identity and will not change
silently.

## Captured Two-Run Evidence

With Git and Go 1.23.5 or newer installed, use a fresh environment for
the wheel and the source distribution containing its example adapter.

```bash
python -m pip install "tracebook-conformance==1.1.0"
python -m pip download --no-deps --no-binary=:all: "tracebook-conformance==1.1.0"
tar -xzf tracebook_conformance-1.1.0.tar.gz
cd tracebook_conformance-1.1.0
```

From that directory, build the two FIFO captures and verify the manifest:

```bash
tracebook-conformance qualify-pair https://github.com/intrepidkarthi/orderbook.git \
  --adapter integrations/intrepid_orderbook \
  --candidate-name 'intrepidkarthi/orderbook CLOB' \
  --candidate-revision 6d2018ad59c1a4f925ab654a1229d387cacf9b2f \
  --tag v0.29.0 --workspace ./orderbook-evidence
```

The repository can also be a local Git repository. The full commit hash selects
the source, including pinned submodules. If supplied, the tag must resolve to
the same commit. Each run has its own candidate, adapter, build and cache
directories. A successful command prints the path to `evidence-manifest.json`.
Record the Tracebook checkout commit or installed wheel digest alongside the manifest.
Each build has a 300-second timeout, configurable with `--build-timeout`.
Use `--timeout` to set the per-response adapter deadline.
Exit 1 retains the failed qualification report for inspection. Exit 2 indicates
an input, build, adapter protocol or verification error. Use a fresh workspace
for every invocation, including a retry. The initial capture is published
with an exclusive directory rename on Linux or macOS. If the filesystem
lacks this operation or another writer creates the directory first, the
command stops before launching the adapter.

For your engine, pass a reviewed executable adapter or a directory containing
an executable `launch` and its dependencies. For a compiled adapter, provide
an executable `build` in that directory. Tracebook runs it once per capture
and starts the resulting `$TRACEBOOK_BUILD_DIR/adapter` for each candidate run.
Both build and runtime start in the captured adapter directory. The build must
use `TRACEBOOK_CANDIDATE_DIR` for engine source and `TRACEBOOK_CACHE_DIR` for
toolchain caches. `TRACEBOOK_CANDIDATE_NAME`, `TRACEBOOK_CANDIDATE_REVISION`
and `TRACEBOOK_CANDIDATE_SNAPSHOT` supply the identity to bind at build time.
The adapter must report the identity of the engine it actually loads.
`TRACEBOOK_CANDIDATE_TAG` is empty unless a tag was specified. Adapter programs
execute with the caller's permissions.

To check an existing capture for a particular candidate revision, supply the
expected revision independently. A genuine packet for an older commit exits 2
with both the expected and observed revisions. Use a new output filename to
retain the original manifest.

```bash
tracebook-conformance evidence-verify orderbook-evidence/evidence-plan.json \
  --expected-revision 6d2018ad59c1a4f925ab654a1229d387cacf9b2f --output review.json
```

### Manual capture

The 1.1.0 wheel supports the manual `evidence-init` and `evidence-verify`
workflow below. Record the wheel hash or Tracebook source commit with the run.

Use the evidence workflow when a qualification result will support a release,
benchmark, or external claim. It pins the candidate before adapter readiness and
requires the same canonical qualification from two prepared roots.

```bash
REVISION=$(git -C /path/to/candidate rev-parse HEAD)
WORKSPACE=$PWD/.tracebook/release-evidence

tracebook-conformance evidence-init /path/to/candidate \
  --workspace "$WORKSPACE" \
  --candidate-name owner/repository \
  --candidate-revision "$REVISION"
```

`evidence-init` strips `.git` from the captured source identity, copies that
exact tree into `runs/run-1/candidate` and `runs/run-2/candidate`, and creates a
separate empty `adapter`, `build`, and `cache` directory for each run. It writes
`evidence-plan.json` last and refuses an existing or source-nested workspace.
Use each run's paths for that run's adapter and build; do not share generated
files between the two runs.

The command prints the candidate snapshot ID. The adapter's `ready` frame must
report that ID and the task-pinned name and revision. Run the plan's canonical
contract in each root, changing only the run number and adapter command:

```bash
SNAPSHOT=$(python -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["candidate"]["snapshot_id"])' \
  "$WORKSPACE/evidence-plan.json")

tracebook-conformance qualify \
  --profile fifo-limit-v1 --suite-version v2 \
  --seed 42 --traces 25 --events-per-trace 200 --max-minimize-runs 100 \
  --candidate-name owner/repository \
  --candidate-revision "$REVISION" \
  --candidate-snapshot "$SNAPSHOT" \
  --candidate-cmd "$WORKSPACE/runs/run-1/adapter/launch" \
  --output-dir "$WORKSPACE/runs/run-1/qualification"
```

Repeat for `run-2`, using only its candidate, adapter, build, cache, and
qualification paths. Then verify the pair:

```bash
tracebook-conformance evidence-verify "$WORKSPACE/evidence-plan.json"
```

Verification fails closed if either captured tree changed; either bundle is
missing, noncanonical, incomplete, or unqualified; candidate identity differs;
or terminal result, deterministic IDs, counts, semantic coverage, or artifact
bytes differ between runs. The verifier also regenerates the seeded workloads
and replays the fixed cases with the bundled reference. It checks trace hashes,
case configuration, compared-event counts, terminal book hashes, and observed
capability counts against that replay. Success writes one exclusive
`evidence-manifest.json` at the workspace root. The workflow prepares and checks
the filesystem contract, but it does not sandbox a compiler or prove that an
adapter avoided undeclared external caches; CI or a disposable host remains the
strongest execution boundary.

## Differential Campaigns

Campaigns generate stateful traces, compare them one at a time, and stop at the
first divergence. The next generated event depends only on the reference
engine's active orders. Candidate output never feeds back into generation.

```bash
tracebook-conformance campaign \
  --profile fifo-limit-v1 \
  --seed 42 \
  --traces 1000 \
  --events-per-trace 200 \
  --max-minimize-runs 100 \
  --candidate-cmd ./my-engine-adapter \
  --corpus-dir .tracebook/corpus \
  --stop-after-first \
  --junit-output .tracebook/campaign.xml
```

Profiles are named and versioned because their generated semantic surface is a
public reproducibility boundary:

| Profile | Generated surface |
| --- | --- |
| `fifo-limit-v1` | FIFO limit orders, partial fills, cancel, reduce, replace, clear, duplicate active IDs, inactive lifecycle requests, multiple symbols, and a structured queue-priority probe |
| `fifo-decimal-v1` | Everything in `fifo-limit-v1`, with quantities drawn from 0.01 to 20,000.00 in steps of 0.01 |
| `fifo-full-v1` | Everything in `fifo-limit-v1`, plus market, IOC, and FOK instructions |
| `fifo-partial-fill-v1` | The `fifo-limit-v1` lifecycle surface with a four-event probe that verifies a partially filled maker keeps priority over a later maker |

### `fifo-limit-v1` Capability Profile

`fifo-limit-v1` is the smallest portable external-engine contract maintained by
Tracebook. A candidate claiming this profile is expected to agree on:

| Capability | Observable contract |
| --- | --- |
| Limit orders | BUY and SELL limit submission, crossing, resting, and partial fills |
| FIFO priority | Price priority followed by insertion order at one price level |
| Cancel | Active cancellation applies; inactive cancellation rejects with `ORDER_NOT_ACTIVE` |
| Reduce | Quantity decreases in place and retains queue priority; a full reduction removes the order |
| Replace | Validated cancel-and-new under the same source ID; replacement loses queue priority |
| Clear | Removes one symbol's resting state without mutating other symbols |
| Active IDs | A duplicate source ID rejects with `DUPLICATE_ORDER_ID` while active |
| Multiple symbols | Source-ID domains and queue state remain independent per symbol |
| Numeric normalization | Tick size `0.01`, half-even price snapping, and 12 quantity decimal places by default |
| Output | Applied/rejected outcome, ordered source-ID trades, resting count, and complete priority-state hash after every event |

The profile deliberately excludes market, IOC, FOK, pro-rata, and self-trade
prevention semantics. It also excludes in-place quantity increases: `reduce`
is a decrement of remaining quantity, while `replace` is cancel-and-new. Use
`fifo-full-v1` for the three additional order instructions. STP and pro-rata
remain covered by the fixed standard suite, not by either generated profile.

`fifo-partial-fill-v1` keeps the same portable capability boundary but changes
the structured probe. Two makers rest at one price, one taker partially fills
the first maker, and a second taker verifies that the first maker's remainder
still executes before the later maker. The profile exists separately so adding
this real-world regression does not change `fifo-limit-v1` traces, hashes, or
failure IDs.

That upsize exclusion defines the versioned profile surface; it is no longer a
limitation of the maintained Rust adapter. In
[`orderbook-rs` #203](https://github.com/joaquinbejar/OrderBook-rs/issues/203),
the maintainer confirmed that `orderbook-rs 0.12.0` with `pricelevel 0.9.1`
materializes snapshots in queue-consumption order, including after an in-place
quantity increase receives a fresh insertion sequence. Tracebook locks that
guarantee with a native snapshot-and-next-trade regression. Any future profile
that adds upsize still needs a new versioned capability contract and portable
regression rather than silently changing `fifo-limit-v1` traces and hashes.

`fifo-decimal-v1` keeps the `fifo-limit-v1` capability boundary, event mix and
priority probe, and changes only the sizes. The other profiles use sizes that
binary floats represent exactly, such as `0.5` and `3`, so an engine with float
residue passes them. A reduction takes half the remaining quantity, rounded down
to `0.01`, or all of it when only `0.01` remains. A replacement that sets a
quantity draws a fresh one.

Generator version 2 specifies SplitMix64 independently of Python's `random`
module and adds a five-event FIFO priority probe in an isolated symbol. Its end
position is `min(events_per_trace, 133 + trace_seed % 43)`, so campaign seed 42
puts the first trace's probe at events 169-173. The probe rests two makers at one
price, reduces and replaces the first maker, then crosses the level. Correct
cancel-and-new replacement semantics fill the second maker first.

For `fifo-partial-fill-v1`, generator version 2 places a four-event probe at the
same deterministic end position. Campaign seed 42 therefore ends the first
trace's probe at event 173. The first three events leave aggregate depth
unchanged between conforming and tail-requeue implementations; the fourth
event exposes the wrong maker ID and reduces to those four causal events.

The same profile, generator version, unsigned 64-bit seed, requested trace
count, and events-per-trace value produce the same campaign ID and trace hashes
across supported Python versions. Changing candidate metadata or behavior does
not change that identity.

The output path must not already exist. Tracebook reserves that exact directory
before starting candidate work and keeps its inode open. It installs every
artifact with descriptor-relative, exclusive creates, writes `campaign.json`,
then removes `.tracebook-campaign-reservation` as the final commit signal. It
never replaces or mutates a re-resolved destination path. A directory that
still contains the reservation marker is incomplete and must be explicitly
removed before retrying; this conservative rule also applies after handled
candidate or write failures. Bundle publication fails closed before creating
the output on platforms where Python lacks descriptor-relative directory
operations; `run_campaign` generation and comparison remain available. Ubuntu
is currently the only release-tested platform for campaign and qualification
artifact publication. Windows publication is unsupported; manually exercised
macOS runs are not a release-gated support claim. A
divergent `--output-dir` run also writes its compatibility layout:

| Path | Contents |
| --- | --- |
| `failure/original.jsonl` | Trace prefix ending at the first drift |
| `failure/original-report.json` | Exact first-divergence semantic report |
| `failure/minimized.jsonl` | Reduced trace that preserves the failure category |
| `failure/minimization.json` | Reduction budget, run count, hashes, and minimality claim |

`--corpus-dir` stores the run under a deterministic failure ID. The bundle adds
top-level `original.jsonl`, `reduced.jsonl`, and `failure.json`; the latter pins
the campaign seed and hash, profile config, candidate identity, original event,
failure class, reduced trace hash, and exact expected reduced divergence. A
failure ID binds the campaign, original and reduced trace hashes, failure class,
and exact reduced divergence. A conformant campaign is stored under a
deterministic `campaign-*` ID instead.

Campaign JSON includes `semantic_coverage`. Coverage is calculated by replaying
only candidate-compared events through the reference engine. It reports
declared, covered, and uncovered capabilities; operation counts; attempted and
applied instruction counts; applied and rejected outcomes; rejection reasons; symbols; trades;
partial-fill evidence; and structured queue-priority probes. It is workload
semantic coverage, not source-code coverage and not evidence that a candidate
supports semantics it declares out of scope.

The command exits `0` when all requested traces conform, `1` on semantic drift,
and `2` for invalid configuration, adapter, protocol, or filesystem errors.
Promote `reduced.jsonl` into a regression suite after reviewing the
candidate and reference semantics.

## What Is Compared

After every source event, the candidate reports:

- whether the event was applied or rejected;
- a stable rejection reason code when rejected;
- ordered trades using source order IDs;
- the number of resting orders;
- a SHA-256 digest of every resting order and its queue position.

Tracebook compares those fields immediately. On a state-digest mismatch it asks
the candidate for a full snapshot and reports the first differing symbol, side,
queue position, order ID, price, remaining quantity, owner, or order type. A
final full snapshot is always requested, even after all per-event hashes agree.

Wall-clock timestamps, internal engine IDs, latency, and implementation-specific
metadata are excluded from semantic comparison. Performance is measured by the
separate benchmark tools.

## Canonical Semantics

The protocol uses normalized `MarketEvent` objects documented in
[`event-replay.md`](event-replay.md). Source `order_id` values remain stable
through replacement even when an engine allocates a new internal ID.

State ordering is part of the contract:

1. Books are sorted lexicographically by symbol.
2. Bids are ordered from highest price to lowest.
3. Asks are ordered from lowest price to highest.
4. Orders at one price are listed in matching-priority order.
5. A symbol first encountered by `new` or `clear` remains present after its book
   becomes empty. This includes a structurally valid `new` that reaches the book
   but is rejected by engine validation. An invalid cancel/reduce/replace for an
   unknown symbol does not create a book.

For FIFO `CANCEL_RESTING`, self-trade prevention is encounter-based. Matching
walks makers in priority order, cancels a same-owner maker when the sweep
reaches it, and continues. Once the incoming quantity is filled, deeper makers
are not inspected or canceled. An engine that pre-cancels every same-owner
maker at a touched price level implements a different, valid policy and should
report that boundary rather than claiming this case.

Only limit orders may appear in resting state. Prices and quantities are decimal
strings, never binary floating-point JSON numbers. Prices use the canonical
tick-grid value, but the reference first divides the parsed IEEE-754 binary64
price by the binary64 tick size and then rounds ties to even. This is not exact
decimal division: with tick size `0.01`, `1.015` snaps to `1.01`, not `1.02`.
Quantities are rounded half-even to the configured
`quantity_decimal_places` (default `12`) before trailing zeroes are removed.
Zero is always `"0"`; exponent notation is forbidden.

FIFO quantity arithmetic is decimal-exact when every order quantity and
price-level total in a trace fits in 15 significant digits on one decimal grid
of at most twelve places. At two decimal places that is just under ten trillion.
Outside that range results are best effort. The smallest FIFO quantity is
`0.000000000001`; a smaller remainder counts as filled. Pro-rata allocation uses
binary ratios, so it also treats a remainder of exactly that size as filled.

A rejected event leaves every resting order and its queue position unchanged.
The empty book created by rule 5 above is the only visible effect. For example,
a replacement whose price rounds to zero is rejected and the original order keeps
its place.

Stable rejection codes in protocol version 1 are:

| Code | Meaning |
| --- | --- |
| `ORDER_NOT_ACTIVE` | Cancel, reduce, or replace could not find the source order |
| `DUPLICATE_ORDER_ID` | A new source ID is already active for that symbol |
| `INVALID_REPLACEMENT` | Replacement parameters failed validation |
| `INVALID_CANCEL` | A cancel request was otherwise invalid |
| `INVALID_ORDER` | Submission or lifecycle input failed another engine rule |

The optional human-readable rejection `message` is retained in reports but is
not compared. This avoids requiring a Rust or Java engine to reproduce Python
exception text.

## Checking The Reference

[`exact_spec.py`](../src/tracebook/conformance/exact_spec.py) is a second
implementation of the FIFO rules above. It favors being read over being fast:
quantities are exact decimals, each book is one list in arrival order, and a
test forbids it from importing the engine. CI compares it with the reference on:

- every campaign profile;
- traces whose events are chosen from the specification's own state, covering all
  four order types, all three self-trade policies, small, large and twelve-place
  quantities, off-grid prices, and prices that round to zero;
- traces with a defect planted in the reference, which must be caught.

When the two disagree, this document decides which is wrong. If it is silent or
ambiguous, clarify it first, in the same pull request, then fix the wrong side.
Never change the specification only to make CI pass.

The specification refuses pro-rata, because this document does not define
pro-rata rounding precisely enough to restate independently, and it refuses
quantities finer than twelve decimal places. The same project wrote the contract,
the reference and the specification, so a shared misreading would pass. Agreement
on tested traces is evidence, not proof.

## Protocol Version 1

The adapter is a long-running child process. Stdin and stdout carry UTF-8 NDJSON.
Stdout is reserved for protocol frames; diagnostics belong on stderr. Tracebook
starts the command as an argument list with no shell interpolation.

Include `trades` on every observation and `state.books` on every snapshot.
Each book must include `bids` and `asks`. Send empty arrays for empty
collections. A missing field leaves the outcome unverified and fails the
protocol check. Frame keys must be unique. Protocol version numbers, event
indexes and completion counts must be JSON integers. Keep the engine's
own `engine.version` a string. The runner accepts up to 16 MiB per stdout
frame in UTF-8, excluding the terminating newline. Larger frames fail the
protocol check even if the adapter never finishes the line.

Host to candidate, once:

```json
{"type":"hello","protocol":"tracebook.conformance","protocol_version":1,"config":{"matching_algorithm":"fifo","tick_size":"0.01","self_trade_policy":"NONE","quantity_decimal_places":12}}
```

Candidate to host:

```json
{"type":"ready","protocol":"tracebook.conformance","protocol_version":1,"engine":{"name":"owner/repository","version":"1.4.2","language":"Rust","revision":"8f31c2a","snapshot_id":"sha256:..."}}
```

`revision` and `snapshot_id` are optional for ordinary comparisons. When
`--candidate-name`, `--candidate-revision`, and `--candidate-snapshot` are
supplied, all three flags are required together and the `ready` metadata must
match before Tracebook sends the first event. Captured two-run evidence always
uses the pinned form.

Host to candidate for each event:

```json
{"type":"event","index":1,"event":{"op":"new","symbol":"TEST","order_id":10,"side":"BUY","order_type":"LIMIT","price":100.0,"quantity":2.0,"owner":7,"timestamp_ns":1}}
```

Candidate to host after applying it:

```json
{"type":"observation","index":1,"outcome":{"status":"applied","reason":null,"message":null},"trades":[],"state_hash":"18de97d9cb98a7ca4dbc2215a748f7fded7607f05782a33338fcc6f6f0b91c62","resting_order_count":1}
```

A trade object has exactly the comparable source fields:

```json
{"symbol":"TEST","buy_order_id":10,"sell_order_id":11,"price":"100","quantity":"0.5"}
```

When Tracebook needs the full state, it sends:

```json
{"type":"snapshot","index":1}
```

The candidate responds:

```json
{
  "type": "snapshot",
  "index": 1,
  "state": {
    "books": [
      {
        "symbol": "TEST",
        "bids": [
          {"order_id":10,"price":"100","remaining_quantity":"2","owner":7,"order_type":"LIMIT"}
        ],
        "asks": []
      }
    ]
  }
}
```

After the final event the host sends `{"type":"finish","event_count":N}`. The
candidate closes its engine and responds with
`{"type":"complete","event_count":N}` only after shutdown succeeds. A shutdown
failure produces an `ADAPTER_ERROR` frame instead, never `complete`, and exits
with status `2`.

The state hash is SHA-256 over the UTF-8 bytes of the `state` object serialized
as compact JSON with object keys sorted lexicographically, arrays retained in
their specified order, and no ASCII escaping requirement for ordinary symbols.
The Python equivalent is:

```python
json.dumps(
    state,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
).encode("utf-8")
```

The compact hash keeps protocol traffic constant per event, but producing a
canonical hash may still require visiting the current resting book. A simple
adapter can therefore spend O(book size) per event on conformance state. These
runs are correctness checks, not latency benchmarks; large-engine adapters may
maintain their own equivalent incremental state representation.

## Python Adapter SDK

Python adapters can implement the small `EngineAdapter` protocol and let
`serve_stdio` handle framing and validation:

```python
from tracebook.conformance import EngineMetadata, serve_stdio


class MyAdapter:
    def __init__(self, config):
        self.metadata = EngineMetadata(
            "owner/repository",
            "1.0",
            "Python",
            revision="8f31c2a",
            snapshot_id="sha256:...",
        )
        self.config = config

    def apply(self, event, index):
        # Apply event and return Observation(...).
        ...

    def snapshot(self):
        # Return BookState(...), preserving matching priority.
        ...

    def close(self):
        ...


raise SystemExit(serve_stdio(MyAdapter))
```

The last two fields are needed only when the invoking command pins candidate
identity. In a captured evidence run, populate them from the immutable task or
`evidence-plan.json`, not by inspecting the host after the adapter starts.

[`examples/conformance_adapter.py`](../examples/conformance_adapter.py) is a
runnable reference. Non-Python adapters implement the same frames directly.

## Bundled Suite

`tracebook-conformance-v2` is the default synthetic, redistributable suite.
Every event file is SHA-256 locked, and `suite_hash` binds the manifest's case
configs, tags, file hashes, description, and suite ID. Version 2 adds a
four-event FIFO case proving that `CANCEL_RESTING` does not remove a deeper
same-owner maker that the sweep never reaches. The suite currently covers:

- FIFO partial fills, reduction, cancel-and-new replacement, queue-priority
  loss, crossed input, and rejected lifecycle events;
- market, IOC, fillable FOK, and unfillable FOK instructions;
- encounter-based `CANCEL_RESTING`, including a deeper same-owner maker, and
  `CANCEL_INCOMING` self-trade prevention;
- pro-rata allocation and subsequent lifecycle operations;
- independent source-ID domains across multiple symbols;
- off-grid tick snapping and a price that snaps to a non-positive tick;
- a deeper two-sided book with cancellation, reduction, replacement, and a
  multi-level sweep.

Suite reports preserve every case report rather than stopping after the first
failed case, making them suitable for CI artifacts.

Suite loading reads each event file once, verifies that exact byte payload, and
retains the parsed events immutably for execution. Later fixture mutation,
replacement, or deletion cannot make a suite report a hash for different
executed events.

Bundled suites are immutable once published. `sample` copies v2 by default;
use `tracebook-conformance sample ./suite --suite-version v1` to reproduce the
original eight-case suite and its historical hash.

## Artifact Contracts

Single-run reports use `artifact_type = "tracebook.conformance.report"` and
include protocol/schema versions, trace SHA-256, exact config, engine metadata,
the number of compared events, final state hash, and the first divergence. If
adapter shutdown also fails after that divergence, optional `close_error`
evidence is attached without replacing the first drift; the command still exits
`2`.

Trace SHA-256 values cover the exact canonical JSONL bytes emitted for normalized
events: UTF-8, sorted object keys, compact separators, one trailing newline per
event, and no non-finite numbers. Non-ASCII symbols remain UTF-8 rather than JSON
escape sequences, so a written trace and its reported hash share one byte
contract.

Minimization reports use
`artifact_type = "tracebook.conformance.minimization"` and include original and
minimized counts, run count and limit (`max_runs` in new reports), reduction percentage, minimality/budget status,
minimized trace hash, target failure category, and the final conformance report.
Reduction tracks the operational status, divergence category, and classified
failure label. A buy- or sell-order-ID mismatch also tracks the triggering
event, the ID field, and the ordered reference and candidate IDs. A specific label cannot
broaden during reduction; a queue-priority failure, for example, cannot become
generic execution drift merely because both use the `trades` category. Removing
causal noise may narrow generic execution drift to the queue-priority defect it
exposes.

Suite reports use `artifact_type = "tracebook.conformance.suite_report"` and
retain the suite hash plus each case's tags, fixture hash, and full report.

Campaign reports use `artifact_type = "tracebook.conformance.campaign"` and
include generator/profile versions, campaign identity, requested and completed
work, candidate metadata, every trace seed and hash, and relative failure-bundle
paths. Campaign artifacts also start at schema version `1`.

Qualification reports use
`artifact_type = "tracebook.conformance.qualification"`. They bind the
qualification selection version, source suite ID and hash, selected fixed
cases, complete suite and campaign reports, semantic coverage checks, candidate
identity, and a deterministic qualification ID. The atomic bundle includes its
JSON and JUnit projections plus the underlying campaign artifacts.

Corpus metadata uses `artifact_type = "tracebook.conformance.failure"`.
Reproduction reports use `artifact_type =
"tracebook.conformance.reproduction"` and preserve expected and observed
failure details plus the full conformance report. All JSON artifact schemas
start at version `1`.

`run`, `suite`, `minimize`, `campaign`, `qualify`, and `reproduce` accept
`--junit-output`. JUnit is a projection of the canonical JSON: divergences are
test failures, a successful minimization is a passing case, and an exact known
failure reproduction is a passing case. Campaign JUnit properties include the
semantic coverage ratio and counts. JSON remains the lossless contract. JUnit
does not annotate pull requests on its own; the CI environment must configure a
compatible report consumer. `campaign` and `qualify` already print concise
counts and coverage for human review in the job log; `qualify` adds PASS/FAIL,
and both commands print reduced-failure details when a divergence exists.

## Boundaries

Conformance means agreement with Tracebook's documented semantics for the given
trace and configuration. It does not prove exchange certification, thread
safety, durability, risk controls, network behavior, or production latency. An
adapter is also responsible for faithfully translating its engine's internal
state into source IDs and canonical snapshots; the final snapshot/hash check
detects inconsistent adapter output but cannot prove an adapter is honest.
