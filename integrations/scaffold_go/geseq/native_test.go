package main

import (
	"errors"
	"math"
	"testing"

	ob "github.com/geseq/orderbook"
	decimal "github.com/geseq/udecimal"
)

func TestCoefficientRoundTrip(t *testing.T) {
	for _, n := range []int64{1, 127, 128, 100_000_000, 1<<53 + 1, math.MaxInt64} {
		if got, err := units(native(n)); err != nil || got != n {
			t.Fatalf("lost native units %d, got %d, %v", n, got, err)
		}
	}
	if native(1).String() != "0.00000001" || native(100_000_000).String() != "1" {
		t.Fatal("unexpected native fixed-point scale")
	}
	for _, n := range []uint64{0, 1 << 63, math.MaxUint64} {
		if _, err := units(decimal.NewI(n, 8)); err == nil {
			t.Fatalf("accepted invalid native quantity %d", n)
		}
	}
}

func TestSideCapacityBeforePriorityLoss(t *testing.T) {
	h := bind(defaultConfig())
	if err := h.open(); err != nil {
		t.Fatal(err)
	}
	for _, e := range []Event{
		{Op: "new", Symbol: "X", OrderID: 1, Side: "SELL", OrderType: "LIMIT", Price: "1", Quantity: "2"},
		{Op: "new", Symbol: "X", OrderID: 2, Side: "SELL", OrderType: "LIMIT", Price: "1", Quantity: "9223370"},
	} {
		if r, err := h.apply(e); err != nil || r.Outcome.Status != "applied" {
			t.Fatalf("seeding failed: %+v %v", r, err)
		}
	}
	r, err := h.apply(Event{Op: "replace", Symbol: "X", OrderID: 1, Quantity: "5"})
	if err != nil || r.Outcome.Reason == nil || *r.Outcome.Reason != InvalidReplacement {
		t.Fatalf("unsafe replacement: %+v %v", r, err)
	}
	state, err := h.state()
	if err != nil || state.count != 2 || state.Books[0].Asks[0] != Limit(1, 0, "1", "2") {
		t.Fatalf("refusal changed live orders: %+v %v", state, err)
	}
}

func TestContradictoryNativeDecisionsFailTheSession(t *testing.T) {
	for _, n := range []*notice{
		nil,
		{ob.MsgAmendOrder, ob.Accepted, 9, native(2), nil},
		{ob.MsgCreateOrder, ob.Accepted, 8, native(2), nil},
		{ob.MsgCreateOrder, ob.Accepted, 9, native(1), nil},
		{ob.MsgCreateOrder, ob.Rejected, 9, native(2), nil},
		{ob.MsgCreateOrder, ob.Accepted, 9, native(2), errors.New("fault")},
	} {
		b := marketBridge{c: Command{Event: Event{OrderID: 9}}, notice: n}
		if err := b.check(ob.MsgCreateOrder, ob.Accepted, 2); err == nil {
			t.Fatalf("accepted inconsistent decision: %+v", n)
		}
	}
	b := marketBridge{c: Command{Event: Event{OrderID: 9}}}
	b.PutOrder(ob.MsgCreateOrder, ob.Accepted, 9, native(2), nil)
	b.PutOrder(ob.MsgCreateOrder, ob.Accepted, 9, native(2), nil)
	if err := b.check(ob.MsgCreateOrder, ob.Accepted, 2); err == nil {
		t.Fatal("accepted duplicate decision")
	}
}

func TestNativeTradingNeedsAnAcceptedCommandAndMatchingIDs(t *testing.T) {
	var q Queue
	q.reset("X", testGrid(t, "0.01", 12, 12))
	if err := q.Add(QueueOrder{1, 1, 3, "SELL", 100, 9}); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"before accept", "taker", "maker", "zero price", "zero lots"} {
		b := marketBridge{c: Command{Event: Event{Symbol: "X", Side: "BUY", OrderID: 2}, queue: &q}}
		if bad != "before accept" {
			b.PutOrder(ob.MsgCreateOrder, ob.Accepted, 2, native(1), nil)
		}
		maker, taker, qty, price := uint64(1), uint64(2), native(1), native(100)
		switch bad {
		case "taker":
			taker = 3
		case "maker":
			maker = 3
		case "zero price":
			price = decimal.Zero
		case "zero lots":
			qty = decimal.Zero
		}
		b.PutTrade(maker, taker, ob.FilledPartial, ob.FilledComplete, qty, price)
		if err := b.check(ob.MsgCreateOrder, ob.Accepted, 1); err == nil || len(b.fills) != 0 {
			t.Fatalf("accepted %s callback", bad)
		}
	}
}
