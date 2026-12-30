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

## Count the code

These counts include comments and blanks after `gofmt`. The
[Intrepid translation](../integrations/scaffold_go/engine.go)
had 193 lines at revision `b2bd212a`. Each current trial replaces only
the generated `engine.go` and pins its module dependencies.

| Go source | Lines |
| --- | ---: |
| Intrepid translation | 112 |
| Crypton translation, including all callbacks | 170 |
| Shared FIFO support in `command.go`, `fifo.go` and `queue.go` | 285 |
| Other shared runtime support | 884 |
| Generated tests, including 245 FIFO helper test lines | 861 |
| Crypton-specific checks | 44 |
| Shared Go benchmark | 65 |

A generated project with Intrepid has 1,281 runtime Go lines. With
Crypton it has 1,339. The shorter Intrepid translation moves work into
shared code and increases total runtime source. Counts exclude module
files, upstream libraries, Python tooling and documentation. This was
an agent-run local exercise. The second engine used a different API
and helped shape the interface. There was no independent timed study
of a new developer.

## Reproduce the observation benchmark

[Cache both module graphs](scaffold-go.md#repeat-the-trials) first.
Run the [benchmark driver](../integrations/scaffold_go/benchmark.py) with
the checkout's Tracebook installed. Omit `--before` when the earlier
revision is unavailable. Use only trusted local Go code.

```sh
d="$(mktemp -d)"
git show b2bd212a:integrations/scaffold_go/engine.go > "$d/before.go"
python integrations/scaffold_go/benchmark.py --before "$d/before.go"
```

The [benchmark](../integrations/scaffold_go/benchmark_test.go) seeds
one symbol and alternates the replacement size of order 1 between
two and one whole units (2,000,000 and 1,000,000 native lots). It requires an applied
result each time and checks the final order, quantity, owner, count and
position. Each timed operation includes native mutation, live
observation, validation, state digest, response encoding to a buffer
and the status check. Setup, final assertions, JSON input parsing,
process startup, pipe I/O and Python replay are outside the timer.

The table shows medians of five 200 ms Go benchmark samples per row
on an Apple M5 Pro, macOS arm64, Go 1.26.5, `-cpu=1`. All three variants
used the same generated support and benchmark. For each binding the
rows ran in the order shown. Timing can vary with local load.

| Binding | Orders | Prices | µs/op | Allocated bytes/op | Allocations/op |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier Intrepid | 32 | 1 | 28.94 | 39,021 | 332 |
| Earlier Intrepid | 512 | 1 | 459.99 | 611,391 | 4,195 |
| Earlier Intrepid | 512 | 512 | 420.64 | 611,342 | 4,195 |
| Current Intrepid | 32 | 1 | 22.49 | 15,707 | 134 |
| Current Intrepid | 512 | 1 | 272.52 | 231,589 | 1,107 |
| Current Intrepid | 512 | 512 | 309.82 | 264,317 | 3,151 |
| Crypton | 32 | 1 | 22.25 | 15,452 | 165 |
| Crypton | 512 | 1 | 291.66 | 230,623 | 1,618 |
| Crypton | 512 | 512 | 638.69 | 309,092 | 3,679 |

Intrepid formerly copied all active orders before each instruction
and again during the observation. It now reuses indexes from the
preceding observation and reads borrowed orders during the required
snapshot. Formatting also reuses adjacent equal prices. These effects
were measured together. Every observation still reads and hashes the
whole book. Crypton also sorts distinct prices and queries each native
level. Allocated bytes per operation exclude retained memory such as
the ID maps. This experiment covers replacement observations only.
