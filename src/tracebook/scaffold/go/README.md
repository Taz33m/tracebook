# Connect a Go engine

Run these commands in this directory with Go 1.21 or newer. The initial
module uses only the standard library.

```sh
go build -o adapter .
go test -run '^TestSupport' ./...
go test ./...
```

The first test command checks the protocol and number conversions. The
second **fails until you wire your engine**. It lists missing callbacks in
`engine.go`, then runs a ten-event FIFO example that checks order priority,
fills, rejections, ID reuse and clear. The untouched binary reports
`ADAPTER_ERROR` during the handshake.

## Start in engine.go

1. Add your module dependency at a pinned revision. In `bind`, allocate a
   fresh adapter for this session and set the actual engine name, version
   and language. Assign its methods to the fields of `Hooks`. For example,
   set `Submit: n.submit,` for a method with signature
   `func (n *native) submit(e Event) (Result, error)`.
2. Wire `Open` to apply the received `Config`. Reject unsupported algorithms
   or self-trade policies with an error. `Close` is optional for engines
   without resources to release. Write diagnostic logs only to stderr.
3. Wire `Submit` and `Snapshot` first. Keep source IDs scoped to their
   symbol. Include an empty book after a clear, a rejected submission
   to a new symbol, or the last fill. A missing-order lifecycle request
   must leave an unseen symbol absent.
4. Add `Cancel`, `Reduce`, `Replace` and `Clear`. Use
   `go test -run '^TestEngine'` while iterating. The server calls hooks
   serially. It reads a fresh snapshot after each operation and again
   when the host asks for one.

For engines with an integer grid, call `grid, err := config.Grid(6)` once
in `Open` if a native lot is 0.000001. Choose the actual native scale,
from 0 through 18. Check conversion errors **before** mutating the book.

| Incoming data | Native translation |
| --- | --- |
| `e.Price` | `ticks, err := grid.PriceTicks(e.Price)` snaps binary64 ties to even. A MARKET instruction needs no price. |
| `e.Quantity` | `lots, err := grid.QuantityUnits(e.Quantity)` rejects rounding or signed 64-bit overflow. |
| `e.Op == "reduce"` | Remove this quantity from remaining size. A full reduction removes the order. Keep priority on partial reduction. |
| `e.Op == "replace"` | `e.Price == ""` or `e.Quantity == ""` means unchanged. Supplied quantity is the new remaining size. Retain source ID, owner and side. Check invalid replacements before canceling. |
| `e.Owner == AnonymousOwner` | Anonymous orders must remain free to trade with one another under self-trade prevention. |

To convert both fields before a native submission or replacement, use
`price, size, err := grid.Order(e, priorPrice, priorRemaining)`. Pass
zeroes for a new order. For a replacement, supply the live order's ticks
and remaining lots. An invalid field fails the whole conversion.

The host sends normalized JSON numbers. Order IDs and owners use `int64`,
timestamps use optional `uint64`. Prices and quantities retain their
`json.Number` text. Engines with other native scales can use those tokens
directly. Check engine-specific aggregate, product and range limits yourself.

## Report what happened

Return `Applied(fills...), nil` or, for example,
`Rejected(NotActive, "no active order"), nil`. Stable rejection constants
are `NotActive`, `DuplicateID`, `InvalidCancel`, `InvalidOrder` and
`InvalidReplacement`. For unmapped IDs, unsupported capabilities or a
broken engine, return `Result{}, err`. A missing callback stops the run.

Populate each `Fill` in native execution order with `Symbol`,
`BuyOrderID`, `SellOrderID`, `Price` and `Quantity`. Resolve maker and
taker IDs before retiring filled orders. In `Snapshot`, append
`Limit(sourceID, owner, grid.Price(ticks), grid.Quantity(lots))` to each
`Book`'s `Bids` or `Asks`. Traverse the native queue in matching priority.
The server sorts symbols, serializes empty arrays, checks decimal values
and computes the state hash. Output precision applies only to reported
quantities. A positive amount rounded to zero stops the session.

## Compare the binary

Rebuild after editing. With the Tracebook CLI installed, run the smallest
trace before moving on to queue priority.

```sh
go build -o adapter .
tracebook-conformance run checks/limit.jsonl --candidate ./adapter
tracebook-conformance run checks/fifo.jsonl --candidate ./adapter
```

Exit 0 means agreement on the selected trace, 1 a semantic difference,
and 2 an operational failure. See `GETTING_STARTED.md` for the other checks.
