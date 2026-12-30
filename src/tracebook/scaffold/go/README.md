# Connect a Go engine

Run these commands here with Go 1.21 or newer. The initial module uses
only the standard library.

```sh
go build -o adapter .
go test -run '^TestSupport' ./...
go test ./...
```

The support tests check protocol framing, number conversions and state
hashes. **The full test run initially fails.** It lists missing callbacks
in `engine.go`. The lifecycle test stops at the first missing hook. Once
you implement the hooks, rerun it to check all ten FIFO events.
The untouched binary reports `ADAPTER_ERROR` during the handshake.

## Choose a binding in engine.go

For a serial FIFO engine with integer ticks and lots, no self-trade
prevention, and one independent instance per symbol, use `BindFIFO`.
When orders can expire or change between commands, use the individual
hooks below.

### FIFO shortcut

Replace the body of `bind` with a call like this once `openMarket` is
defined. Use the real engine identity and native scale.

```go
id := Identity{Name: "my-engine", Version: "1.0.0", Language: "Go"}
return BindFIFO(config, id, 6, openMarket)
```

Implement `openMarket(symbol string) (FIFOMarket, error)` to return a
fresh native market. Clear closes that instance and opens a new one.
An optional `Close() error` also runs at session shutdown.

* `Execute(c Command) (Result, error)` calls the engine. For new and
  replace, `c.Ticks` and `c.Lots` give the full requested price and size.
  For reduce, `c.Lots` gives the amount to remove. `c.Active` contains
  the original, unrounded observation for amendments and cancellation.
  Check native limits before mutation. Use `c.Fill(incomingNativeID,
  buyNativeID, sellNativeID, ticks, lots)` on each actual execution and
  pass the returned fills to `Applied` in execution order.
* `Read(q *Queue) error` visits the live native orders in price and time
  priority. Call `q.Add(QueueOrder{SourceID: id, NativeID: token, Owner:
  owner, Side: "BUY", Ticks: ticks, Remaining: lots})` for each resting
  limit. Use the actual side, either `"BUY"` or `"SELL"`. Return any
  error. Both IDs must be positive uint64 values and unique within this
  symbol. If the engine uses client IDs directly, supply that ID twice.

Each observation rebuilds the ID indexes from the live book. The helper
uses them to find active orders, reject duplicates and fill in omitted
replacement fields. Never retain a borrowed `Command` or `Queue` for
asynchronous work. Integer values and total lots per side must fit
positive int64. See `command.go`, `queue.go` and their tests.

### Individual hooks

1. Pin your dependency. In `bind`, allocate a fresh adapter for each session
   and set its actual engine name, version and language. Assign methods or
   closures to the fields of `Hooks`. For example, use `Submit: n.submit,`
   for `func (n *native) submit(e Event) (Result, error)`.
2. Apply `config` in `Open`. Return an error for unsupported matching or
   self-trade policies. `Close` is optional. Send any logs to stderr.
3. Start with `Submit` and `Snapshot`. Return `Applied(fills...), nil` in
   native execution order or, for example, `Rejected(NotActive, "missing"), nil`.
   Return `Result{}, err` for adapter faults or unsupported instructions.
4. Use source IDs scoped to the symbol. Resolve both sides of each `Fill`
   before retiring completed orders. For `Snapshot`, append
   `Limit(id, owner, price, remaining)` to each `Book`'s `Bids` or `Asks`
   in native priority order. Include empty books after clear, full fills
   or rejected submissions. Unknown lifecycle requests create no book.
5. Wire `Cancel`, `Reduce`, `Replace` and `Clear`. Reduce removes a quantity
   and preserves priority. Replace sets the new remaining size, retaining
   source ID, side and owner. Check invalid inputs before any cancellation.

## Integer engines

Call `grid, err := config.Grid(6)` once if a native lot is 0.000001.
Choose the real native scale from 0 through 18. Check all conversion errors.

| Operation | Helper |
| --- | --- |
| Submit | `ticks, lots, err := grid.Order(e, 0, 0)` |
| Replace | `ticks, lots, err := grid.Order(e, oldTicks, remainingLots)` |
| Reduce | `delta, err := grid.QuantityUnits(e.Quantity)` |
| Report a fill or remainder | `grid.Price(ticks)`, `grid.Quantity(lots)` |

Handle `ErrOutputPrecision` as an adapter error before mutation. A positive
native lot that would print as zero cannot be reported at this precision.
An invalid order size or a price that snaps to zero ticks is a business
refusal. Return `Rejected(InvalidOrder, err.Error()), nil` for a new order
or `Rejected(InvalidReplacement, err.Error()), nil` for an amendment.

Prices snap to even ticks after binary64 division. Incoming quantities must
fit exactly. Output precision rounds only reported quantities. Check
native arithmetic limits separately. Engines with other representations
can read `e.Price` and `e.Quantity` as `json.Number`, empty when omitted.

## Check the binary

```sh
go test -run '^TestEngine' ./...
go build -o adapter .
tracebook-conformance run checks/limit.jsonl --candidate ./adapter
tracebook-conformance run checks/fifo.jsonl --candidate ./adapter
```

Exit 0 means agreement on the selected trace, 1 a semantic difference,
and 2 an operational failure. See `GETTING_STARTED.md` for more checks.
