# API Stability

Tracebook 1.x maintains compatibility for the public interfaces below.
The [1.x baseline](contracts/public-v1.json) records top-level imports, public
call signatures, enum values, command defaults and mutually exclusive flags shared by
`tracebook` and `tracebook-conformance`. CI checks it on each supported Python
minor. Review additions explicitly. Removing a supported name, changing a
default with observable effects, or making an optional argument mandatory
requires a new major version, with the urgent security exception below.

### Native order evidence

`tracebook.recording.check_order_state` and `tracebook check-state` accept
[order observations](order-state.md). Version 1 examples cover both
[a clean capture](contracts/control-v1.json) and
[contradictions](contracts/affected-v1.json). Both run as exact fixtures in CI,
including the original-byte digest, quantities as decimal strings, line
numbers, counts and violation codes. Exit 0 means consistent, 1 means
contradictory, and 2 indicates an input or I/O error. Consumers must check
`artifact_type` and `schema_version`, tolerate additional fields, and reject
unsupported versions. Existing fields retain their meaning and type.
Console prose, progress and visual layout may change.

### Agent cases and replies

The [case, reply and verification contracts](connect-agent.md#contracts)
use schema 1 for recordings and schema 2 for two builds. The verifier uses the installed package to regenerate the selected case.
Run it in an environment with the same version that created the export. Case IDs intentionally change with the
recording bytes, scope, task, recipe or version. A reply is a closed
schema. Unknown keys must never silently become execution options.

## Compatibility Intent

- Top-level imports listed in `tracebook.__all__` are public.
- Installed `tracebook-*` console commands are public.
- Benchmark, simulation, event-log, replay-summary, corpus, conformance,
  minimization, suite-report, campaign, failure-corpus, and reproduction JSON
  structures are public artifacts and require schema tests plus changelog notes
  when changed. JUnit is a documented projection of those JSON artifacts; it
  does not imply pull-request annotation unless CI configures a reporter to
  consume it.
- Objects returned by order submission, lookup, recent-trade, and callback APIs
  are detached from internal mutable state.
- Normalized replay `order_id` values are source identifiers; replacement keeps
  them addressable even when the engine allocates a new internal id.
- `EventLog` version 2 and normalized replay-summary version 2 add
  priority-preserving `reduce` lifecycle events. Version 1 event logs remain
  readable; summary consumers should branch on `schema_version`.
- Corpus schema version 1 binds canonical source, events, and golden state by
  hash. A format change must create a new schema version; changing a fixture's
  corpus ID requires explicit review.
- Conformance protocol version 1 and its observation/state wire structures are
  public cross-language contracts. Bundled suite v1 and suite v2 both use
  manifest schema version 1; suite v2 is the current default, while suite v1 is
  retained for explicit historical reproduction. Conformance artifact types
  also use schema version 1. Changing field meaning, state ordering, decimal
  normalization, or hashing requires an explicit protocol/schema version
  decision. `suite_hash` binds case configuration and fixture identity; an
  intentional suite edit must update it.
- Protocol-v1 engine metadata may add the optional `revision` and `snapshot_id`
  identity fields. Ordinary adapters may omit them; a command using the three
  task-pinned `--candidate-*` flags requires an exact match before any event is
  sent. Evidence plan schema v1 and evidence manifest schema v1 are public
  artifacts for the canonical captured two-run qualification workflow.
- Campaign artifact schema version 1 is public. Campaign generator version 2,
  the built-in versioned profile definitions, seed derivation, and trace hashes
  are reproducibility contracts. An intentional generation change requires a
  new generator or profile version rather than silently changing existing
  campaign output.
- `OrderBook.get_resting_orders()` returns detached orders in matching-priority
  order. Same-price list order is observable public behavior.

Private methods, internal matching data structures, dashboard layout internals,
and non-campaign synthetic generator implementation details may change within
1.x.
Adapters under `integrations/` are maintained source examples, not installed
package APIs. Their upstream revision, native compatibility trace, and expected
profile are pinned, but private APIs used to inspect an external engine can
change only with an integration test and documentation update.

Operating-system portability is not an artifact compatibility promise. The
atomic campaign and qualification evidence path is release-tested on Ubuntu and
requires descriptor-relative filesystem operations; Windows publication is
currently unsupported and fails closed rather than weakening atomicity.

## Deprecation Policy

Deprecations appear in the changelog with a replacement and migration
instructions at least one minor release before removal in a new major.
An urgent security fix may immediately disable unsafe behavior in a minor
or patch release. Document the affected versions, changed behavior and
migration in the advisory and changelog. All other incompatible interface
changes wait for a major release. Correctness fixes can change incorrect verdicts. Document the scope and
re-run affected evidence. A recorded qualification belongs to its original
reference version, even when the candidate stays unchanged.
