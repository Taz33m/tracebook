// Capture a coarse or fine series directly from intrepidkarthi/orderbook.
// Run this file alone from ../intrepid_orderbook to use the pinned Go module.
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
	if len(os.Args) != 2 || (os.Args[1] != "fine" && os.Args[1] != "coarse") {
		panic("choose fine or coarse")
	}
	c := matching.DefaultConfig("TEST")
	c.ProRata = true
	c.SelfTradePrevention = matching.STPAllow
	c.Clock = func() time.Time { return time.Unix(0, 0).UTC() }
	book := matching.NewEngine(c)
	out := json.NewEncoder(os.Stdout)

	// examples/snapshots/series/pro-rata.jsonl, with a price tick of 0.01
	// and six-place native lots. The last buy consumes both residuals.
	for i, input := range []struct {
		id, owner string
		side      types.Side
		lots      int64
	}{
		{"11", "1", types.SideSell, 1000000},
		{"12", "2", types.SideSell, 2000000},
		{"13", "3", types.SideBuy, 1000000},
		{"14", "4", types.SideBuy, 2000000},
	} {
		order, err := types.NewOrder(input.owner, c.Symbol, input.side, types.OrderTypeLimit, 10000, input.lots, types.TIFGoodTillCancel)
		if err != nil {
			panic(err)
		}
		order.ClientOrderID = input.id
		if result := book.Process(order); result.Status == types.OrderStatusRejected {
			panic(fmt.Sprint(result.RejectionReason))
		}
		if os.Args[1] == "fine" || (i+1)%2 == 0 {
			if err := out.Encode(map[string]any{"index": i + 1, "book": book.TakeSnapshot()}); err != nil {
				panic(err)
			}
		}
	}
}
