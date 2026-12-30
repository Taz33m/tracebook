package main

import (
	"math"
	"testing"
)

func TestSupportCommandUsesUnroundedLiveLotsForAmendments(t *testing.T) {
	cfg := defaultConfig()
	cfg.QuantityDecimalPlaces = 1
	g, _ := cfg.Grid(3)
	var q Queue
	q.reset("M", g)
	for _, o := range []QueueOrder{{1, 8, 7, "SELL", 99, 1234}, {2, 10, -1, "SELL", 100, 4_000}} {
		if err := q.Add(o); err != nil {
			t.Fatal(err)
		}
	}
	e := Event{Op: "replace", Symbol: "M", OrderID: 1, Price: "1.01"}
	c, r, err := q.prepare(e)
	if r != nil || err != nil || c.Side != "SELL" || c.Owner != 7 || c.Ticks != 101 || c.Lots != 1234 ||
		c.Active.NativeID != 8 || c.Room != math.MaxInt64-4000 {
		t.Fatalf("incorrect replacement %+v %v %v", c, r, err)
	}
	e.Price, e.Quantity = "", "0.02"
	if _, r, err := q.prepare(e); r != nil || err != ErrOutputPrecision {
		t.Fatal("output conversion became a business rejection")
	}
	e.Op, e.Quantity = "reduce", "1.234"
	if c, r, err := q.prepare(e); r != nil || err != nil || c.Lots != 1234 {
		t.Fatal("failed full reduction")
	}
	e.Quantity = "1.235"
	if _, r, err := q.prepare(e); r == nil || err != nil || *r.Outcome.Reason != InvalidOrder {
		t.Fatal("over-reduction passed")
	}
}

func TestSupportCommandResolvesBothSidesAndRejectsUnknownOrConflictingTrades(t *testing.T) {
	g, _ := defaultConfig().Grid(3)
	var q Queue
	q.reset("M", g)
	for _, o := range []QueueOrder{{math.MaxUint64, 8, 7, "BUY", 100, 1000}, {2, 10, -1, "SELL", 102, 1000}} {
		if err := q.Add(o); err != nil {
			t.Fatal(err)
		}
	}
	c, _, _ := q.prepare(Event{Op: "new", Symbol: "M", OrderID: 7, Side: "SELL", Price: "1", Quantity: "1"})
	if f, err := c.Fill(9, 8, 9, 100, 500); err != nil || f != (Fill{"M", math.MaxUint64, 7, "1", "0.5"}) {
		t.Fatalf("wrong fill: %+v %v", f, err)
	}
	for _, ids := range [][3]uint64{{9, 9, 8}, {9, 8, 10}, {9, 1, 9}, {9, 10, 9}, {0, 8, 0}, {10, 8, 10}} {
		if _, err := c.Fill(ids[0], ids[1], ids[2], 100, 500); err == nil {
			t.Fatalf("accepted inconsistent native IDs %v", ids)
		}
	}
	c, refusal, err := q.prepare(Event{Op: "replace", Symbol: "M", OrderID: math.MaxUint64, Price: "1.02"})
	if err != nil || refusal != nil || c.Ticks != 102 {
		t.Fatalf("wrong replacement price: %d ticks, %+v, %v", c.Ticks, refusal, err)
	}
	if f, err := c.Fill(8, 8, 10, c.Ticks, 500); err != nil || f != (Fill{"M", math.MaxUint64, 2, "1.02", "0.5"}) {
		t.Fatalf("wrong ID after same-ID replace: %+v %v", f, err)
	}
}
