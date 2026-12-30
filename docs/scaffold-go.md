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

## What to implement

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

Order IDs and owners use signed 64-bit integers. The anonymous owner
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
client order field, and reads `RestingOrders` for snapshots.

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

## Repeat the trial

The binding takes 190 lines including comments and blanks after `gofmt`.
That count covers engine translation only. The generated protocol,
numeric helpers and test code are separate. An agent wrote this binding locally
using a known engine and existing pins. It does not measure first-time
onboarding by an independent developer.

```sh
(cd integrations/intrepid_orderbook && GOWORK=off go mod download)
TRACEBOOK_TEST_GO_NATIVE=1 python -m pytest -q tests/test_scaffold_go.py
```

The [test](../tests/test_scaffold_go.py) builds from rendered bytes with
module downloads disabled. It runs the generated tests, three profile
qualifications with seed 42 and the retained FOK difference. Locally, each
of `fifo-limit-v1`, `fifo-decimal-v1` and `fifo-partial-fill-v1` passed
three fixed cases and 25 generated traces of 200 events, with all ten
profile capabilities observed. These results apply to the pinned binding
and those profiles only.
