package main

import (
	"encoding/binary"
	"fmt"
	"math"

	ob "github.com/geseq/orderbook"
	decimal "github.com/geseq/udecimal"
)

const revision = "088c6cfe3e284e207cf9ffe1ffd04364e5ff32a7"

// LIMIT only. The engine compares prices and adds/subtracts quantities.
// Encode one tick or one 1e-12 lot as one 1e-8 native unit.
func native(units int64) decimal.Decimal { return decimal.NewI(uint64(units), 8) }

func units(value decimal.Decimal) (int64, error) {
	// This pinned udecimal exposes its unsigned coefficient as a varint.
	data, err := value.MarshalBinary()
	n, size := binary.Uvarint(data)
	if err != nil || size != len(data) || n == 0 || n > math.MaxInt64 {
		return 0, fmt.Errorf("invalid native coefficient %v", value)
	}
	return int64(n), nil
}

type marketBridge struct {
	book   *ob.OrderBook
	owners map[uint64]int64
	token  uint64
	c      Command
	fills  []Fill
	fault  error
	notice *notice
}

type notice struct {
	action ob.MsgType
	status ob.OrderStatus
	id     uint64
	size   decimal.Decimal
	err    error
}

func bind(cfg Config) Hooks {
	id := Identity{Name: "geseq/orderbook", Version: "v0.0.0-20260725040736-088c6cfe3e28", Revision: revision, Language: "Go"}
	return BindFIFO(cfg, id, 12, func(string) (FIFOMarket, error) {
		b := &marketBridge{owners: make(map[uint64]int64)}
		b.book = ob.NewOrderBook(b, ob.WithOrderPoolSize(256), ob.WithOrderQueuePoolSize(64))
		return b, nil
	})
}

func (b *marketBridge) PutOrder(action ob.MsgType, status ob.OrderStatus, id uint64, size decimal.Decimal, err error) {
	if b.notice != nil {
		b.fault = fmt.Errorf("duplicate native decision for order %d", id)
	}
	b.notice = &notice{action, status, id, size, err}
}

func (b *marketBridge) PutTrade(maker, taker uint64, _, _ ob.OrderStatus, qty, price decimal.Decimal) {
	if b.fault != nil {
		return
	}
	if b.notice == nil || b.notice.status != ob.Accepted {
		b.fault = fmt.Errorf("trade before accepted order %d", taker)
		return
	}
	ticks, err := units(price)
	if err != nil {
		b.fault = err
		return
	}
	lots, err := units(qty)
	if err != nil {
		b.fault = err
		return
	}
	buy, sell := maker, taker
	if b.c.Side == "BUY" {
		buy, sell = sell, buy
	}
	f, err := b.c.Fill(b.c.OrderID, buy, sell, ticks, lots)
	if err != nil {
		b.fault = err
		return
	}
	b.fills = append(b.fills, f)
}

func (b *marketBridge) check(action ob.MsgType, status ob.OrderStatus, size int64) error {
	if b.fault != nil {
		return b.fault
	}
	n := b.notice
	if n == nil || n.action != action || n.id != b.c.OrderID || n.status != status ||
		n.err != nil || !n.size.Equal(native(size)) {
		return fmt.Errorf("unexpected %s decision for %d: %+v", action, b.c.OrderID, n)
	}
	return nil
}

func (b *marketBridge) Execute(c Command) (Result, error) {
	if c.OrderType != "LIMIT" {
		return Result{}, fmt.Errorf("geseq trial requires LIMIT, got %s", c.OrderType)
	}
	if (c.Op == "new" || c.Op == "replace") && c.Lots > c.Room {
		return Rejected(c.RejectionCode(), "side would exceed signed lot capacity"), nil
	}
	b.c, b.notice, b.fills, b.fault = c, nil, nil, nil
	b.token++
	size, ticks := c.Lots, c.Ticks
	switch {
	case c.Op == "reduce" && size < c.Active.Remaining:
		size, ticks = c.Active.Remaining-size, c.Active.Ticks
		fallthrough
	case c.Op == "replace" && (ticks != c.Active.Ticks || size > c.Active.Remaining):
		b.book.AmendOrder(b.token, c.OrderID, native(size), native(ticks))
		return Applied(b.fills...), b.check(ob.MsgAmendOrder, ob.Accepted, size)
	case c.Op != "new":
		// A same-price non-increase would retain priority via AmendOrder.
		b.book.CancelOrder(b.token, c.OrderID)
		if err := b.check(ob.MsgCancelOrder, ob.Canceled, c.Active.Remaining); err != nil {
			return Result{}, err
		}
		if c.Op != "replace" {
			return Applied(), nil
		}
		b.token++
		b.notice = nil
	}
	side := ob.Buy
	if c.Side == "SELL" {
		side = ob.Sell
	}
	b.book.AddOrder(b.token, c.OrderID, ob.Limit, side, native(size), native(ticks), decimal.Zero, ob.None)
	if err := b.check(ob.MsgCreateOrder, ob.Accepted, size); err != nil {
		return Result{}, err
	}
	b.owners[c.OrderID] = c.Owner
	return Applied(b.fills...), nil
}

func (b *marketBridge) Read(q *Queue) error {
	s := b.book.Snapshot()
	live := make(map[uint64]int64, len(s.Bids)+len(s.Asks))
	for _, side := range []struct {
		orders []ob.RestingOrder
		side   ob.SideType
		label  string
	}{{s.Bids, ob.Buy, "BUY"}, {s.Asks, ob.Sell, "SELL"}} {
		for _, o := range side.orders {
			owner, ok := b.owners[o.ID]
			if !ok || o.Side != side.side || o.Class != ob.Limit || o.Flag != ob.None || !o.TrigPrice.IsZero() {
				return fmt.Errorf("unexpected native order %d on %s", o.ID, side.label)
			}
			price, err := units(o.Price)
			if err != nil {
				return err
			}
			left, err := units(o.Qty)
			if err != nil {
				return err
			}
			if err := q.Add(QueueOrder{o.ID, o.ID, owner, side.label, price, left}); err != nil {
				return err
			}
			live[o.ID] = owner
		}
	}
	b.owners = live
	return nil
}
