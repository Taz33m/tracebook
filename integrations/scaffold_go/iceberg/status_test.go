// Exercise the public engine API directly. No Tracebook adapter or reference.
package iceberg_test

import (
	"flag"
	"testing"

	"github.com/intrepidkarthi/orderbook/pkg/matching"
	"github.com/intrepidkarthi/orderbook/pkg/types"
)

var stale = flag.Bool("expect-stale", false, "require the exact discrepancy on the original pins")

func limit(t *testing.T, user string, side types.Side, size int64) *types.Order {
	t.Helper()
	order, err := types.NewOrder(user, "X", side, types.OrderTypeLimit, 100, size, types.TIFGoodTillCancel)
	if err != nil {
		t.Fatal(err)
	}
	return order
}

func TestIcebergResult(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		offered, total, display int64
	}{
		{"no_cross", 0, 2, 1},
		{"first_peak", 1, 2, 1},
		{"two_peaks", 2, 3, 1},
		{"partial_reload", 3, 4, 2},
		{"full_cross", 2, 2, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := matching.NewEngine(matching.DefaultConfig("X"))
			if tc.offered > 0 {
				ask := e.Process(limit(t, "seller", types.SideSell, tc.offered))
				if ask.Status != types.OrderStatusNew {
					t.Fatalf("initial ask: %+v", ask)
				}
			}
			ib, err := types.NewIcebergOrder(limit(t, "buyer", types.SideBuy, tc.total), tc.display)
			if err != nil {
				t.Fatal(err)
			}
			result := e.ProcessIceberg(ib)
			var traded int64
			for _, trade := range result.Trades {
				traded += trade.Quantity
			}
			open := tc.total - tc.offered
			if result.RejectionReason != nil || traded != tc.offered || ib.TotalRemaining() != open {
				t.Fatalf("unexpected settlement: trades=%d remaining=%d result=%+v", traded, ib.TotalRemaining(), result)
			}
			resting := e.RestingOrders()
			t.Logf("reported=%s order=%s traded=%d remaining=%d resting=%d", result.Status, result.Order.Status, traded, open, len(resting))
			if open == 0 {
				if result.Status != types.OrderStatusFilled || result.Order.Status != types.OrderStatusFilled || len(resting) != 0 {
					t.Fatal("complete fill must close the order")
				}
				return
			}
			if len(resting) != 1 || resting[0].ID != ib.Order.ID || !resting[0].IsActive() ||
				resting[0].Status != result.Order.Status || resting[0].RemainingQty != 1 {
				t.Fatalf("missing active bid for one lot: %+v", resting)
			}
			want := result.Order.Status
			if *stale && tc.offered >= tc.display {
				want = types.OrderStatusFilled
			}
			if result.Status != want {
				t.Errorf("reported %s, want %s", result.Status, want)
			}
			// A new counterparty can still trade the purportedly finished order.
			next := e.Process(limit(t, "witness", types.SideSell, 1))
			if len(next.Trades) != 1 || next.Trades[0].MakerOrderID != ib.Order.ID || next.Trades[0].Quantity != 1 {
				t.Fatalf("next sell did not execute against the original order: %+v", next)
			}
		})
	}
}
