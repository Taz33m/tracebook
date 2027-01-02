# A filled order that still trades

An iceberg shows only a slice of its total size. When a slice trades,
the engine may put the next slice on the book. In two revisions of
`intrepidkarthi/orderbook`, the caller can receive `FILLED` for the
first slice while the same order ID remains available to trade.

## Two orders reproduce it

1. Rest a one-lot sell at 100.
2. Submit a two-lot iceberg buy at 100 with one lot displayed.

The native result contains one trade for one lot. Its `Status` is
`FILLED`, its `Order.Status` is `NEW`, and `RestingOrders()` shows
one live bid with the same ID. A third seller executes against that ID.
A consumer that treats the result as terminal would drop a live order.

Removing the sell leaves an untouched iceberg. Removing the buy leaves
only the sell. With one lot per slice, two lots is the smallest total
that allows a refill. The third order is an independent observation of
the live remainder and is unnecessary to trigger the discrepancy.

## Inspect the native observations

With this checkout installed, run the [order-state check](../order-state.md).
The original returns 1 for three inconsistent observations. The local
control returns 0. Each fresh engine has its own session in the capture.

```sh
tracebook check-state integrations/scaffold_go/iceberg/affected.jsonl
tracebook check-state integrations/scaffold_go/iceberg/control.jsonl
```

## Check the result directly

The [Go regression](../../integrations/scaffold_go/iceberg/status_test.go)
calls the native API without an adapter. From the Tracebook source root
with Go 1.24+, Python 3 and a POSIX shell, run

```sh
python -m pip install .
sh integrations/scaffold_go/iceberg/verify.sh
```

The script verifies the pinned modules for [v0.32.0](https://github.com/intrepidkarthi/orderbook/blob/893831039a396fab292fceb8ebf648582632d2ec/pkg/matching/engine.go#L1480-L1530)
and [ec6b2c5b](https://github.com/intrepidkarthi/orderbook/blob/ec6b2c5b90cf87f6475cfcd37962f23d02d4de3f/pkg/matching/engine.go#L1500-L1552).
For each pin it first requires the discrepancy, then runs the same
cases and the upstream matching package tests against a temporary copy.
Both runs capture the return status, order status, cumulative trade
quantity, total remaining and visible lots before the next seller arrives.
The script compares these captures with the saved JSONL and checks both
verdicts through the CLI. Go populates its module cache. The script edits only the temporary copy.

| Sell size | Buy total / display | Traded | Open | Reported | Local control |
| ---: | ---: | ---: | ---: | --- | --- |
| 0 | 2 / 1 | 0 | 2 | NEW | NEW |
| 1 | 2 / 1 | 1 | 1 | FILLED | NEW |
| 2 | 3 / 1 | 2 | 1 | FILLED | NEW |
| 3 | 4 / 2 | 3 | 1 | FILLED | PARTIALLY_FILLED |
| 2 | 2 / 1 | 2 | 0 | FILLED | FILLED |

In `ProcessIceberg`, the initial settlement supplies the returned status.
The refill loop keeps new trades but discards the status and reason.
The [local control](../../integrations/scaffold_go/iceberg/verify.sh)
uses the existing lookup after the refill loop. If a slice rests and
the initial settlement returned `FILLED`, it reports the live order's
status. This narrows the original 0.9.0 experiment to resting refills.
Rejected and cancelled refills keep their previous behavior.

```go
if _, resting := e.book.Get(ib.Order.ID); !resting {
    delete(e.icebergOrders, ib.Order.ID)
} else if status == types.OrderStatusFilled {
    status = ib.Order.Status
}
```

## Who found it

The maintainer recorded this behavior on 19 August 2026 in
[`ICEBERG-ADMISSION.md` §1.4](https://github.com/intrepidkarthi/orderbook/blob/ec6b2c5b90cf87f6475cfcd37962f23d02d4de3f/docs/ICEBERG-ADMISSION.md?plain=1#L200-L205)
and left it for a separate change. Tracebook reached it independently on
1 January 2027 and contributes the two-order reproducer, the regression and
the local correction, submitted as
[issue #37](https://github.com/intrepidkarthi/orderbook/issues/37).

## What the status could mean

This experiment reports the last slice's state. A venue could instead
define a cumulative partially filled state. Both interpretations require
distinguishing a live remainder from a completed order. There is no
upstream fix yet. The [three-engine comparison](../engine-comparison.md)
covers separate FIFO profiles and uses a different Intrepid pin.
