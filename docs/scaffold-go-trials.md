# Two Go bindings, one set of starter checks

Both bindings pass the eight starter checks. Only one agrees with
Tracebook on a buy that crosses a cheaper ask. Try it with the
[Crypton binding](../integrations/scaffold_go/crypton/engine.go)
from the repository root. Use Go 1.24 or newer.

```sh
project="$(mktemp -d)/crypton"
src=integrations/scaffold_go/crypton
tracebook-conformance scaffold go "$project"
cp "$src/engine.go" "$src/go.mod" "$src/go.sum" "$project/"
(
  set -e
  cd "$project"
  export GOWORK=off
  go test -mod=readonly ./...
  go build -mod=readonly -o adapter .
  tracebook-conformance doctor . --candidate ./adapter
)
tracebook-conformance run "$src/regressions/crossing-buy.jsonl" --candidate "$project/adapter"
```

The last command exits **1** at event 2. An ask for 5 rests at 100.01.
A buyer bids 100.02 for 1. The candidate reports 100.02 at
`$.observation.trades[0].price`, while Tracebook reports 100.01.
The same trace matches the [Intrepid binding](scaffold-go.md#try-a-real-binding-from-a-checkout).

## How the two bindings work

Both trials use [the FIFO helper](scaffold-go.md#choose-the-smaller-interface-when-it-fits),
one synchronous native engine per symbol, and six decimal places for
native lots. The helper supplies duplicate, inactive and invalid-quantity
checks before native execution. A pass on those cases describes the
binding as a whole.

* [Intrepid v0.26.0](../integrations/scaffold_go/engine.go) assigns
  native order IDs. Its client field carries the positive uint64 source
  ID. The binding reads borrowed order pointers only during the live
  observation, checks native notional and side capacity, and uses native
  fill prices and quantities. It still exposes the unfillable FOK
  rejection described in the [first trial](scaffold-go.md).
* [Crypton v0.3.11](../integrations/scaffold_go/crypton/go.mod) uses
  the source ID directly. The binding reads native queues by price and
  checks both the order count and individual order lookups. Owners are
  binding metadata maintained by order callbacks because this engine
  has no account field. Owner checks cannot establish native account
  handling. The trial accepts only LIMIT orders, supplies ample funding,
  and uses the spot convention of buys locking quote and sells locking
  base. The native [trade price selection](https://github.com/cryptonstudio/crypton-matching-engine/blob/e4535f81277b401cea070a703394e7d8f2c059d5/matching/engine_matching.go)
  uses the quote-locked price in this case. The binding passes the
  execution callback's price through.

The Crypton trial represents each tick and lot as one native micro-unit
in its 12-place fixed-point scale. It caps each submitted value at
10¹² ticks or lots, keeping products at or below 10³⁶ in uint128.
Unsupported instructions fail the adapter. A native task failure can
follow partial mutation and also fails the adapter. Neither trial tests
balances, clocks or background activity.

## What qualification found

The [offline tests](../tests/test_scaffold_go.py) use seed 42 with
three fixed cases and a budget of 25 generated traces of 200 events
per profile. The Intrepid binding qualified on all three profiles.
Crypton differed on trade price, stopping each generated campaign on
its first trace.

| Profile | First generated difference | Reference | Crypton | Reduced replay |
| --- | ---: | ---: | ---: | --- |
| `fifo-limit-v1` | Event 14 | 100.01 | 100.02 | [2 events](../integrations/scaffold_go/crypton/regressions/crossing-buy.jsonl) |
| `fifo-decimal-v1` | Event 10 | 99.99 | 100.01 | [3 events](../integrations/scaffold_go/crypton/regressions/crossing-replace.jsonl) |
| `fifo-partial-fill-v1` | Event 14 | 100.01 | 100.02 | [2 events](../integrations/scaffold_go/crypton/regressions/crossing-buy.jsonl) |

Each reduced case reproduces the price difference and passes with
Intrepid. The tests also exercise partial fills, price-only replacements
after reduction, maximum uint64 source IDs and invalid replacements.
Results are limited to these pins, configurations and traces.
