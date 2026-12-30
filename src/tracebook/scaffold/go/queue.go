package main

import (
	"fmt"
	"math"
)

// QueueOrder is one native resting limit in integer ticks and lots.
// NativeID can equal SourceID for an engine that uses client IDs directly.
type QueueOrder struct {
	SourceID, NativeID uint64
	Owner              int64
	Side               string
	Ticks, Remaining   int64
}

// Queue assembles one fresh native snapshot and indexes its live identifiers.
// Only the indexes survive until the next command. Matching stays in the engine.
type Queue struct {
	grid       *Grid
	fault      error
	book       Book
	orders     map[uint64]QueueOrder
	sources    map[uint64]uint64
	bids, asks int64
	lastTicks  int64
	price      string
}

func (q *Queue) reset(symbol string, grid *Grid) {
	if q.orders == nil {
		q.orders = make(map[uint64]QueueOrder)
		q.sources = make(map[uint64]uint64)
	}
	clear(q.orders)
	clear(q.sources)
	q.grid, q.book, q.fault = grid, Book{Symbol: symbol}, nil
	q.bids, q.asks, q.lastTicks = 0, 0, 0
}

// Add in native priority order. Never sort rows to repair a broken queue.
func (q *Queue) Add(o QueueOrder) error {
	// A callback-based reader may be unable to interrupt its traversal.
	if q.fault == nil {
		q.fault = q.appendOrder(o)
	}
	return q.fault
}

func (q *Queue) appendOrder(o QueueOrder) error {
	if o.SourceID == 0 || o.NativeID == 0 || q.sources[o.NativeID] != 0 || q.orders[o.SourceID].SourceID != 0 {
		return fmt.Errorf("invalid or duplicate source/native IDs %d/%d", o.SourceID, o.NativeID)
	}
	if o.Ticks <= 0 || o.Remaining <= 0 {
		return fmt.Errorf("order %d requires positive ticks and remaining lots", o.SourceID)
	}
	side, total := &q.book.Bids, &q.bids
	switch o.Side {
	case "BUY":
	case "SELL":
		side, total = &q.book.Asks, &q.asks
	default:
		return fmt.Errorf("unknown native side %q", o.Side)
	}
	if *total > math.MaxInt64-o.Remaining {
		return fmt.Errorf("native %s quantity exceeds int64 lots", o.Side)
	}
	remaining := q.grid.Quantity(o.Remaining)
	if remaining == "0" {
		return ErrOutputPrecision
	}
	if q.lastTicks != o.Ticks {
		q.lastTicks, q.price = o.Ticks, q.grid.Price(o.Ticks)
	}
	*side = append(*side, Limit(o.SourceID, o.Owner, q.price, remaining))
	*total += o.Remaining
	q.orders[o.SourceID], q.sources[o.NativeID] = o, o.SourceID
	return nil
}
