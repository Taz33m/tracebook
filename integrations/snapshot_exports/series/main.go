// Capture a coarse or fine series directly from intrepidkarthi/orderbook.
// Run this file alone from ../intrepid_orderbook to use the pinned Go module.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"time"

	"github.com/intrepidkarthi/orderbook/pkg/matching"
	"github.com/intrepidkarthi/orderbook/pkg/types"
)

func main() {
	if len(os.Args) < 2 || len(os.Args) > 3 || (os.Args[1] != "fine" && os.Args[1] != "coarse") {
		panic("usage: capture fine|coarse [cycles]")
	}
	cycles := uint64(1)
	if len(os.Args) == 3 {
		n, err := strconv.ParseUint(os.Args[2], 10, 32)
		if err != nil || n == 0 {
			panic("cycles must be a positive integer")
		}
		cycles = n
	}
	c := matching.DefaultConfig("TEST")
	c.ProRata = true
	c.SelfTradePrevention = matching.STPAllow
	c.Clock = func() time.Time { return time.Unix(0, 0).UTC() }
	book := matching.NewEngine(c)
	out := json.NewEncoder(os.Stdout)

	// examples/snapshots/series/pro-rata.jsonl, with a price tick of 0.01
	// and six-place native lots. The last buy consumes both residuals.
	workload := []struct {
		owner string
		side  types.Side
		lots  int64
	}{
		{"1", types.SideSell, 1000000},
		{"2", types.SideSell, 2000000},
		{"3", types.SideBuy, 1000000},
		{"4", types.SideBuy, 2000000},
	}
	period := uint64(len(workload))
	for i := uint64(0); i < cycles*period; i++ {
		input := workload[i%period]
		order, err := types.NewOrder(input.owner, c.Symbol, input.side, types.OrderTypeLimit, 10000, input.lots, types.TIFGoodTillCancel)
		if err != nil {
			panic(err)
		}
		order.ClientOrderID = strconv.FormatUint(i+11, 10)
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
