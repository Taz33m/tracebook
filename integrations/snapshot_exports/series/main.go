// Capture a coarse or fine series directly from intrepidkarthi/orderbook.
// Run this file alone from ../intrepid_orderbook to use the pinned Go module.
package main

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"time"

	"github.com/intrepidkarthi/orderbook/pkg/matching"
	"github.com/intrepidkarthi/orderbook/pkg/types"
)

// Express only this fixture's integral tick and lot amounts in the canonical
// floating-point spelling. Reject a grid change instead of silently rounding it.
func wholeAmount(amount, unit int64) json.Number {
	if amount%unit != 0 {
		panic("non-integral amount outside the pro-rata fixture")
	}
	return json.Number(strconv.FormatInt(amount/unit, 10) + ".0")
}

func writeInput(encoder *json.Encoder, order *types.Order) {
	if order.Type != types.OrderTypeLimit || order.TimeInForce != types.TIFGoodTillCancel || order.PostOnly {
		panic("unexpected order instruction in pro-rata fixture")
	}
	id, err := strconv.ParseInt(order.ClientOrderID, 10, 64)
	if err != nil {
		panic(err)
	}
	owner, err := strconv.ParseInt(order.UserID, 10, 64)
	if err != nil {
		panic(err)
	}
	side := "SELL"
	if order.Side == types.SideBuy {
		side = "BUY"
	} else if order.Side != types.SideSell {
		panic("unexpected side in pro-rata fixture")
	}
	// encoding/json sorts map keys and terminates each compact object with LF.
	if err := encoder.Encode(map[string]any{
		"op": "new", "order_id": id, "order_type": "LIMIT", "owner": owner,
		"price": wholeAmount(order.Price, 100), "quantity": wholeAmount(order.Quantity, 1000000),
		"side": side, "symbol": order.Symbol, "timestamp_ns": nil,
	}); err != nil {
		panic(err)
	}
}

func main() {
	withInputs := flag.Bool("input-digests", false, "hash each order before dispatch")
	flag.Parse()
	mode := flag.Arg(0)
	if flag.NArg() > 2 || (mode != "fine" && mode != "coarse") {
		panic("usage: capture [--input-digests] fine|coarse [cycles]")
	}
	cycles := uint64(1)
	if flag.NArg() == 2 {
		n, err := strconv.ParseUint(flag.Arg(1), 10, 32)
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
	prefix := sha256.New()
	input := json.NewEncoder(prefix)
	input.SetEscapeHTML(false)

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
		command := workload[i%period]
		order, err := types.NewOrder(command.owner, c.Symbol, command.side, types.OrderTypeLimit, 10000, command.lots, types.TIFGoodTillCancel)
		if err != nil {
			panic(err)
		}
		order.ClientOrderID = strconv.FormatUint(i+11, 10)
		if *withInputs {
			writeInput(input, order)
		}
		if result := book.Process(order); result.Status == types.OrderStatusRejected {
			panic(fmt.Sprint(result.RejectionReason))
		}
		if mode == "fine" || (i+1)%2 == 0 {
			frame := map[string]any{"index": i + 1, "book": book.TakeSnapshot()}
			if *withInputs {
				frame["input_sha256"] = fmt.Sprintf("sha256:%x", prefix.Sum(nil))
			}
			if err := out.Encode(frame); err != nil {
				panic(err)
			}
		}
	}
}
