// Capture the upstream exports as-is. Run from ../intrepid_orderbook so the
// dependency versions and checksums come from the maintained integration.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/intrepidkarthi/orderbook/pkg/matching"
	"github.com/intrepidkarthi/orderbook/pkg/types"
)

func main() {
	if len(os.Args) != 2 {
		panic("choose empty, orders, checkpoint, depth, top or l3")
	}
	c := matching.DefaultConfig("TEST")
	c.SelfTradePrevention = matching.STPAllow
	c.Clock = func() time.Time { return time.Unix(0, 0).UTC() }
	book := matching.NewEngine(c)

	// The same limit orders as examples/snapshots/go/events.jsonl, in ticks
	// of 0.01 and lots of 0.000001. The last sale partially fills the first bid.
	submit := func(id, owner string, side types.Side, ticks, lots int64) {
		order, err := types.NewOrder(owner, c.Symbol, side, types.OrderTypeLimit,
			ticks, lots, types.TIFGoodTillCancel)
		if err != nil {
			panic(err)
		}
		order.ClientOrderID = id
		if result := book.Process(order); result.Status == types.OrderStatusRejected {
			panic(fmt.Sprint(result.RejectionReason))
		}
	}
	mode := os.Args[1]
	if mode != "empty" {
		submit("81", "7", types.SideBuy, 10025, 3000000)
		submit("92", "8", types.SideBuy, 10025, 2750000)
		submit("43", "9", types.SideBuy, 10000, 1000000)
		submit("26", "4", types.SideSell, 10150, 125000)
		submit("55", "5", types.SideSell, 10000, 1250000)
	}
	var dump any
	switch mode {
	case "empty", "checkpoint":
		dump = book.TakeSnapshot()
	case "orders":
		dump = book.RestingOrders()
	case "depth":
		dump = book.Snapshot(10)
	case "top":
		dump = book.Snapshot(1)
	case "l3":
		dump = book.Book().SnapshotL3(10)
	default:
		panic("unknown export")
	}
	out := json.NewEncoder(os.Stdout)
	out.SetIndent("", "  ")
	if err := out.Encode(dump); err != nil {
		panic(err)
	}
}
