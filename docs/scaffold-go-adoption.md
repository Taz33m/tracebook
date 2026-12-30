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
