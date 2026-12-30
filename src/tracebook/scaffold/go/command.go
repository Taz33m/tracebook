package main

import (
	"fmt"
	"math"
)

// Command borrows the prior live snapshot until Execute returns. Lots is the
// amount to remove for reduce, the new remaining size for replace.
type Command struct {
	Event
	Active      QueueOrder // zero for new
	Ticks, Lots int64
	Room        int64 // capacity on this side after removing Active
	queue       *Queue
}

func (c Command) RejectionCode() string {
	switch c.Op {
	case "replace":
		return InvalidReplacement
	case "cancel":
		return InvalidCancel
	default:
		return InvalidOrder
	}
}

func (q *Queue) prepare(e Event) (Command, *Result, error) {
	reject := func(code, message string) (Command, *Result, error) {
		r := Rejected(code, message)
		return Command{}, &r, nil
	}
	active, found := q.orders[e.OrderID]
	if e.Op == "new" && found {
		return reject(DuplicateID, "already active")
	}
	if e.Op != "new" && !found {
		return reject(NotActive, "unknown order")
	}
	if found {
		e.Side, e.Owner, e.OrderType = active.Side, active.Owner, "LIMIT"
	}
	c := Command{Event: e, Active: active, queue: q}
	total := q.bids
	if e.Side == "SELL" {
		total = q.asks
	}
	c.Room = math.MaxInt64 - (total - active.Remaining)
	switch e.Op {
	case "cancel":
	case "reduce":
		amount, err := q.grid.QuantityUnits(e.Quantity)
		if err != nil || amount > active.Remaining {
			return reject(InvalidOrder, "invalid reduction")
		}
		if left := active.Remaining - amount; left > 0 && q.grid.Quantity(left) == "0" {
			return Command{}, nil, ErrOutputPrecision
		}
		c.Lots = amount
	case "new", "replace":
		var err error
		// FIFO accepts exactly 1e-12 and rejects smaller orders. Compare
		// native lots before output rounding can hide a business refusal.
		minLots := power10(max(0, q.grid.nativePlaces-12))
		c.Ticks, c.Lots, err = q.grid.order(e, active.Ticks, active.Remaining, minLots)
		if err == ErrOutputPrecision {
			return Command{}, nil, err
		}
		if err != nil {
			return reject(c.RejectionCode(), err.Error())
		}
	default:
		return Command{}, nil, fmt.Errorf("unsupported queue operation %q", e.Op)
	}
	return c, nil, nil
}

// Fill resolves a native buy/sell pair against the submitting order and the
// previous queue. Fully consumed makers can already be gone from the engine.
func (c Command) Fill(incoming, buy, sell uint64, ticks, lots int64) (Fill, error) {
	maker, taker := buy, sell
	if c.Side == "BUY" {
		maker, taker = sell, buy
	}
	q := c.queue
	source := q.sources[maker]
	if incoming == 0 || taker != incoming || maker == taker || source == 0 ||
		source == c.OrderID || q.orders[source].Side == c.Side ||
		(q.sources[incoming] != 0 && q.sources[incoming] != c.OrderID) {
		return Fill{}, fmt.Errorf("inconsistent native fill: incoming %d, buy %d, sell %d", incoming, buy, sell)
	}
	buy, sell = source, c.OrderID
	if c.Side == "BUY" {
		buy, sell = sell, buy
	}
	return Fill{c.Symbol, buy, sell, q.grid.Price(ticks), q.grid.Quantity(lots)}, nil
}
