# Connect a Go matching engine

Generate a project with Go 1.21 or newer and the Tracebook CLI installed.

```sh
tracebook-conformance scaffold go my-adapter
cd my-adapter
go build -o adapter .
go test -run '^TestSupport' ./...
go test ./...
```

The support tests pass without a native dependency. The full test run
starts red. Look for lines such as `engine.go: implement Reduce to remove
a quantity without losing priority`. Each missing callback has a separate
subtest. A ten-event FIFO test also checks the actual book and fills, so
returning success for every event still fails on the first submission.

## Choose the smaller interface when it fits

For a serial FIFO engine with an independent instance per symbol and
self-trade policy `NONE`, see [BindFIFO](../src/tracebook/scaffold/go/fifo.go).
A constructor and two methods replace the individual operation hooks.
Use this path only if the live book cannot change between commands,
including through background expiry.

* `Execute(Command)` receives tick and lot counts. The helper validates
  inputs, scopes IDs to each symbol, rejects missing and duplicate IDs
  and uses exact remaining lots for omitted replacement sizes. Use the
  native result to populate fills and decisions. For a reduce, the size
  is the number of lots to subtract.
* `Read(*Queue)` visits **every** live order in price and queue priority.
  Supply source ID, native ID, owner, side, ticks and remaining lots via
  `Queue.Add`. A new snapshot rebuilds both ID indexes and side totals.
  `Command.Fill` can then resolve the IDs of makers removed by a trade.

This path assumes integer ticks and lots, with signed 64-bit limits
on each price, size and total lots per side. Each symbol starts empty.
Clear replaces its instance, calling `Close() error` when provided.
See the [generated instructions](../src/tracebook/scaffold/go/README.md#fifo-shortcut)
and [two real bindings](scaffold-go-trials.md).

## Individual operation hooks

Start in [engine.go](../src/tracebook/scaffold/go/engine.go). Bind a fresh
native instance or connection per process. The generated server negotiates
[protocol v1](conformance.md#protocol-version-1), calls the binding serially,
hashes snapshots and closes the session before reporting completion.

| Hook | Native responsibility |
| --- | --- |
| `Identity`, `Open` | Identify the actual build and apply the requested configuration. Fail unsupported profiles at startup. |
| `Submit` | Translate the order instruction and self-trade policy. Return actual native fills in execution order. |
| `Cancel`, `Reduce` | Find an active source ID within its symbol. Reduce subtracts a quantity and retains queue priority. |
| `Replace` | Supply omitted values from the live order. Keep source ID, side and owner when the engine assigns a new ID. |
| `Clear` | Reset one symbol and retain its empty book. |
| `Snapshot` | Return every order from native queues in matching priority, including the original source ID and owner. |
| `Close` | Optionally shut down native resources. A failed shutdown fails the comparison. |

Use `Applied(fills...)` or `Rejected(code, detail)` for order decisions.
A Go error aborts the session. The server uses the
[stable rejection codes](conformance.md#canonical-semantics) in
[result.go](../src/tracebook/scaffold/go/result.go).
Write logs to stderr. Keep stdout exclusively for protocol frames.

Order IDs use positive unsigned 64-bit integers. Owners use signed
64-bit integers. The anonymous owner
`-1` never triggers self-trade prevention. Timestamps are optional unsigned
64-bit integers. Price and quantity retain their normalized JSON tokens.
For an integer engine, `config.Grid(nativePlaces)` provides checked tick and
lot conversion. It rejects quantities that need rounding at the native
scale. Reporting precision affects only output. An amount that rounds to
zero cannot be reported as a positive fill or remainder.

## Try a real binding from a checkout

The [trial binding](../integrations/scaffold_go/engine.go) replaces one
generated Go file. It uses the
[maintained integration's dependency pins](../integrations/intrepid_orderbook/go.mod)
for `intrepidkarthi/orderbook` v0.26.0, which requires Go 1.23.5 or newer.
It calls the native matching engine, maps order IDs using the native
client order field, and consumes `Book().Orders()` in native priority
order. The engine and its borrowed pointers stay on one goroutine.

Run these commands from the repository root.

```sh
project="$(mktemp -d)/adapter-project"
tracebook-conformance scaffold go "$project"
cp integrations/scaffold_go/engine.go "$project/"
cp integrations/intrepid_orderbook/go.mod integrations/intrepid_orderbook/go.sum "$project/"
(
  set -e
  cd "$project"
  export GOWORK=off
  go mod edit -module=example.com/tracebook-adapter
  go test -mod=readonly ./...
  go build -mod=readonly -o adapter .
  tracebook-conformance run checks/fifo.jsonl --candidate ./adapter
)
```

This binding supports FIFO with self-trade policy `NONE`, six native
decimal places and signed 64-bit ticks and lots. Its order checks guard
native notional and side totals. An unfillable FOK exposes a real contract
difference. The native engine rejects it while Tracebook applies it with
no fills. From the same shell, expect exit 1 for this comparison.

```sh
tracebook-conformance run integrations/intrepid_orderbook/regressions/fok-rejection-reduced.jsonl \
  --candidate "$project/adapter"
```

## Repeat the trials

The [second binding and benchmark](scaffold-go-trials.md) use Go 1.24
or newer. To run both bindings from rendered bytes, first cache the two
pinned module graphs. Tests disable Go module downloads.

```sh
(cd integrations/intrepid_orderbook && GOWORK=off go mod download)
(cd integrations/scaffold_go/crypton && GOWORK=off go mod download)
TRACEBOOK_TEST_GO_NATIVE=1 python -m pytest -q tests/test_scaffold_go.py
```

The original eight checks passed with both bindings. All of their
executions were at equal limits, which could hide a rule for pricing a
cross. Three new checks exercise a buy above the ask, a sell below the
bid and a replacement that crosses the spread. Intrepid now passes
11/11. Crypton passes 9/11 and differs on `cross-buy` and `cross-replace`.
Only Intrepid qualified on the three tested profiles.

### Update an existing project

If doctor reports missing fixtures in an earlier starter, generate a
fresh project with the same language. Keep your existing binding. From
the project directory, copy only the missing checks. For an original
eight-check Go starter, use

```sh
fresh="$(mktemp -d)/project"
tracebook-conformance scaffold go "$fresh"
cp -n "$fresh"/checks/cross-*.jsonl checks/
tracebook-conformance doctor . --candidate ./adapter
```

Keep custom traces outside `checks/`. Doctor verifies every selected
fixture before launching the adapter. Use `--only cross-sell` before
`--candidate` to check one direction. The summary lists every skipped
case. A selected pass makes no claim about those cases.
