# Revisit the 865-line Go adapter

The [original study](qualification-design-partners.md#public-package-qualification-and-core-only-review-unit)
reported **865 lines** for a standalone adapter to `geseq/orderbook`.
The [new translation](../integrations/scaffold_go/geseq/engine.go) uses
**174 lines** with the generated Go starter. Both passed the same 21 checks
and three FIFO qualifications. They disagree on three precision probes.

The engine-specific file is 691 lines shorter. The starter also brings
1,186 shared runtime lines. Counting the whole candidate
gives **1,360 Go lines**. This measures how much translation an integrator
needs to supply in this example. It cannot establish time saved by a new
developer or adoption by the engine maintainer.

## Try the public engine

Use Go 1.23 or newer and the Tracebook CLI installed from this checkout.
Review the [engine license](https://github.com/geseq/orderbook/blob/088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7/LICENSE)
and [tree license](https://github.com/geseq/orderbook/blob/088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7/LICENSE-RBTREE).
The build and candidate run with your permissions. Run from the repository
root. The module downloads populate the cache for subsequent offline runs.

```sh
work=$(mktemp -d)
src=integrations/scaffold_go/geseq
project="$work/adapter"
tracebook scaffold go "$project"
cp "$src"/engine.go "$src"/go.mod "$src"/go.sum "$src"/*_test.go "$project/"
(
  set -e
  cd "$project"
  export GOWORK=off GOTOOLCHAIN=local
  go mod download
  export GOPROXY=off
  go mod verify
  go test -mod=readonly -count=1 ./...
  go build -mod=readonly -o adapter .
  tracebook doctor . --extended --candidate ./adapter
)
```

Expect exit 0 and `21/21 extended starter checks passed`. The support
code and generated tests are unchanged. The two extra Go test files
exercise native boundaries and the priority control below.

### Why a smaller order can change the next trade

Place bids 1 and 2 at 100 for four and two units. Set the first bid's
size to one. Now submit a sell for two units. The
[control](../integrations/scaffold_go/geseq/priority_test.go) changes only
how the size change reaches the unmodified native engine.

```sh
(cd "$project" && GOWORK=off GOPROXY=off go test -v -run '^TestSamePriceDecrease$' .)
tracebook doctor "$project" --extended --only smaller-replace --candidate "$project/adapter"
```

| Operation used for the change | First bid in native snapshot | First buyer in the native fill |
| --- | ---: | ---: |
| Native same-price decrease | 1 | 1 |
| Replacement by cancel and re-entry | 2 | 2 |

[AmendOrder](https://github.com/geseq/orderbook/blob/088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7/orderbook.go#L306-L350)
retains priority for a same-price non-increase. This fits a partial
`reduce`. A full reduction cancels. A `replace` must lose priority even
when the new size is smaller or equal, so the translation validates the
request before canceling and re-entering it under the same source ID.
That two-call path assumes a single writer. A failed second call stops
the adapter and cannot restore the original queue position.

For a price change or size increase the new translation uses the native
amendment directly. The historical adapter canceled and re-entered every
replacement. Both read native trades in callback order and use detached
FIFO snapshots. The binding stores owner IDs because the engine has no
owner field. Owner checks cover the translation only.

### Where the translations disagree

Use the same shell and project to try an order with a fractional tail
beyond the starter's 12 native decimal places.

```sh
tracebook run "$src/boundaries/fractional-tail.jsonl" --candidate "$project/adapter"
```

Expect exit **1** at event 1. The reference applies the order while the
starter reports `INVALID_ORDER` at `$.observation.outcome.reason`.
The following probes run separately from all qualification campaigns.

| Input | Reporting places | Reference | Archived adapter | Starter |
| --- | ---: | --- | --- | --- |
| [Submit 0.0000000000006](../integrations/scaffold_go/geseq/boundaries/subminimum.jsonl) | 12 | Reject | Apply | Reject |
| [Submit 1.0000000000003](../integrations/scaffold_go/geseq/boundaries/fractional-tail.jsonl) | 12 | Apply | Apply | Reject |
| [Submit 1.25, reduce by 0.25](../integrations/scaffold_go/geseq/boundaries/coarse-output.jsonl) | 0 | Apply both | Reject event 2 | Apply both |

```sh
tracebook run "$src/boundaries/coarse-output.jsonl" --quantity-decimal-places 0 --candidate "$project/adapter"
```

The archived adapter rounds input sizes to the reporting precision,
then rescales them for an eight-place decimal. The starter keeps fixed
lots of 10⁻¹² and rejects sizes it cannot represent exactly. It encodes
each lot and each price tick as one 10⁻⁸ native unit. This works for
comparing prices and adding or subtracting sizes in this LIMIT-only
trial. The native numbers are scaled and cannot be used directly as cash
amounts. Positive tick counts, lot counts and total lots per side must
fit signed 64-bit integers. A positive remainder that rounds to zero
cannot be reported. The adapter reports a precision error.

The starter supports FIFO with self-trade policy `NONE`. Unsupported
order classes fail the adapter, including `MARKET`, `IOC` and `FOK`.
The historical adapter returned a business rejection for non-limit
orders. No qualification here covers those classes.

## Repeat the side-by-side comparison

The July 2026 study names `88e80980`, the common base of
[draft #30](https://github.com/geseq/orderbook/pull/30) and
[core-only #31](https://github.com/geseq/orderbook/pull/31).
The adapter and the amendment method were in the proposed changes.
On July 25 the maintainer merged #31. That merge added the native
API without taking on the adapter or its CI job.

| Input to the trial | Public revision |
| --- | --- |
| Merged engine | [088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7](https://github.com/geseq/orderbook/commit/088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7) |
| Archived adapter | [c548804a7b3836fc56ce7e892961c927e04ad60c](https://github.com/Taz33m/orderbook/blob/c548804a7b3836fc56ce7e892961c927e04ad60c/cmd/tracebook-adapter/main.go) |
| Original baseline | [88e80980c691bcb62be8bd59ef9b2c04706e7c51](https://github.com/geseq/orderbook/commit/88e80980c691bcb62be8bd59ef9b2c04706e7c51) |

From this Tracebook checkout, after caching the public engine above,
run the first command for the generated binding alone. The second and
third commands add the historical comparison.

```sh
python -m integrations.scaffold_go.geseq > "$work/starter.json"
go mod download -json github.com/Taz33m/orderbook@c548804a7b3836fc56ce7e892961c927e04ad60c
python -m integrations.scaffold_go.geseq --with-draft > "$work/paired.json"
```

The [builder](../integrations/scaffold_go/geseq/build.py) disables module
downloads during the trial. It checks the draft module checksum and
both adapter file hashes. It compares all 26 Go files outside the old
adapter, plus `go.mod` and `go.sum`, byte for byte across the module
archives. The archives differ only in the README, an old qualification
workflow and the adapter directory. The two temporary executables use
the same [pinned dependency graph](../integrations/scaffold_go/geseq/go.mod).
The draft binary uses its original `main.go` with the draft commit as the
link-time version. The historical unit tests are counted but the paired
command runs only the generated and new native Go tests.

The [trial](../integrations/scaffold_go/geseq/study.py) requires clean
starter checks and qualifications. It refuses to emit a paired report if
the suite hash, selected fixed cases, campaign IDs, per-trace hashes or
coverage counts differ. The JSON keeps the separate `boundaries` results
even on success. Exit 0 means the study completed. Inspect that section
for semantic differences outside the three profiles.

### Measured workloads

The local run used Tracebook 0.8.0, Go 1.26.5 and macOS arm64. Both
adapters matched 11/11 standard cases and 21/21 including the extra
ten. Each row below describes each candidate separately, using suite
v2, seed 42 and a minimization budget of 100 runs.

| Profile | Fixed | Generated | Events | Capabilities | Candidate runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fifo-limit-v1` | 3/3 | 25/25 | 5,000 | 10/10 | 28 |
| `fifo-decimal-v1` | 3/3 | 25/25 | 5,000 | 10/10 | 28 |
| `fifo-partial-fill-v1` | 3/3 | 25/25 | 5,000 | 10/10 | 28 |

The `fifo-limit-v1` campaign ID matched the original study's
`sha256:59d70645ff13f12fa4af23af69631714df22ef5f25cd1104b0c1124f98f71f6a`.
That study used Tracebook 0.5.0. Engine identity, package version and
the starter's smaller initial pool sizes differ. Timings and complete
qualification IDs are outside this comparison.

### Count the files

Physical Go lines include comments and blanks. Both columns exclude
dependency sources, module manifests and the Python research harness.
The generated runtime count excludes the template `engine.go`, which the
translation replaces.

| Go source | Archived | Starter |
| --- | ---: | ---: |
| Engine-specific file including any inline protocol support | 865 | 174 |
| Generated runtime | 0 | 1,186 |
| Total runtime | 865 | 1,360 |
| Trial-specific tests | 130 | 165 |
| Generated tests | 0 | 945 |

The [shared support](../src/tracebook/scaffold/go) includes 295 lines of
FIFO helpers and 891 other runtime lines for framing, conversions,
validation and hashing. The starter also performs adapter-side checks
for duplicates and inactive IDs. Those cases exercise the full binding.
The implementation is a local trial by the Tracebook project. The
upstream maintainer has accepted the native API only.

With both archives cached, run the executable comparisons from the
repository root.

```sh
TRACEBOOK_TEST_GESEQ=1 TRACEBOOK_TEST_GESEQ_DRAFT=1 python -m pytest -q tests/test_scaffold_go_adoption*.py
```
