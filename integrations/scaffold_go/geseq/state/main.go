// Standalone order-state capture. No Tracebook adapter or shadow book.
package main

import (
	"encoding/json"
	"os"

	ob "github.com/geseq/orderbook"
	d "github.com/geseq/udecimal"
)

type observer struct {
	status          string
	filled, removed d.Decimal
}

func (o *observer) PutOrder(action ob.MsgType, status ob.OrderStatus, id uint64, size d.Decimal, err error) {
	if err != nil {
		panic(err)
	}
	if id != 1 {
		return
	}
	switch {
	case action == ob.MsgCreateOrder && status == ob.Accepted:
		o.status = "NEW"
	case action == ob.MsgCancelOrder && status == ob.Canceled:
		o.status = "CANCELLED"
		o.removed = size
	default:
		panic("unexpected decision for maker")
	}
}

func (o *observer) PutTrade(maker, taker uint64, status, _ ob.OrderStatus, qty, price d.Decimal) {
	if maker != 1 || (taker != 2 && taker != 3) || !price.Equal(d.NewI(100, 0)) {
		panic("unexpected trade")
	}
	switch status {
	case ob.FilledPartial:
		o.status = "PARTIALLY_FILLED"
	case ob.FilledComplete:
		o.status = "FILLED"
	default:
		panic("unexpected maker status")
	}
	o.filled = o.filled.Add(qty)
}

func main() {
	out := json.NewEncoder(os.Stdout)
	for _, end := range []string{"fill", "cancel"} {
		o := new(observer)
		b := ob.NewOrderBook(o, ob.WithOrderPoolSize(64), ob.WithOrderQueuePoolSize(64))
		capture := func() {
			remaining := d.Zero
			// No status field on a deleted object. Distinguish completion from
			// cancellation using the operation, and measure open lots by ID.
			native := "FILLED"
			if live := b.Order(1); live != nil {
				remaining = live.Qty
				native = "NEW"
				if !remaining.Equal(d.NewI(5, 0)) {
					native = "PARTIALLY_FILLED"
				}
			} else if !o.removed.IsZero() {
				native = "CANCELLED"
			}
			var visible any
			for _, order := range b.Snapshot().Bids {
				if order.ID == 1 {
					if visible != nil {
						panic("duplicate maker")
					}
					visible = order.Qty.String()
				}
			}
			if err := out.Encode(map[string]any{
				"session": "geseq-" + end, "symbol": "X", "order_id": "1",
				"status": o.status, "order_status": native, "total": "5",
				"filled": o.filled.String(), "withdrawn": o.removed.String(),
				"remaining": remaining.String(), "resting": visible,
			}); err != nil {
				panic(err)
			}
		}
		add := func(id uint64, side ob.SideType, n uint64) {
			b.AddOrder(id, id, ob.Limit, side, d.NewI(n, 0), d.NewI(100, 0), d.Zero, ob.None)
			capture()
		}
		add(1, ob.Buy, 5)
		add(2, ob.Sell, 2)
		if end == "cancel" {
			b.CancelOrder(3, 1)
			capture()
		} else {
			add(3, ob.Sell, 3)
		}
	}
}
