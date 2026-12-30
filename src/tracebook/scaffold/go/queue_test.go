package main

import (
	"math"
	"slices"
	"testing"
)

func TestSupportQueuePreservesNativePriorityAcrossRebuilds(t *testing.T) {
	g, _ := defaultConfig().Grid(6)
	var q Queue
	q.reset("X", g)
	for _, o := range []QueueOrder{
		{math.MaxUint64, 7, -1, "BUY", 100, 1000000},
		{2, 9, 0, "SELL", 125, 500000},
		{1, 1, 19, "BUY", 100, 250000},
	} {
		if err := q.Add(o); err != nil {
			t.Fatal(err)
		}
	}
	b := q.book
	if !slices.Equal(b.Bids, []Resting{Limit(math.MaxUint64, -1, "1", "1"), Limit(1, 19, "1", "0.25")}) ||
		!slices.Equal(b.Asks, []Resting{Limit(2, 0, "1.25", "0.5")}) ||
		q.bids != 1250000 || q.asks != 500000 || q.sources[7] != math.MaxUint64 {
		t.Fatalf("wrong projection: %+v", q)
	}
	q.reset("X", g)
	if err := q.Add(QueueOrder{1, 7, 9, "BUY", 200, 1}); err != nil {
		t.Fatal(err)
	}
	if len(q.orders) != 1 || q.sources[7] != 1 || q.sources[9] != 0 || q.bids != 1 || q.asks != 0 ||
		b.Bids[0].OrderID != math.MaxUint64 {
		t.Fatal("new observation reused a retired ID, total or returned queue")
	}
}

func TestSupportQueueRejectsContradictions(t *testing.T) {
	g, _ := defaultConfig().Grid(0)
	var q Queue
	q.reset("X", g)
	if err := q.Add(QueueOrder{1, 2, 0, "BUY", 100, math.MaxInt64}); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []QueueOrder{
		{0, 1, 0, "SELL", 1, 1},
		{2, 0, 0, "SELL", 1, 1},
		{1, 3, 0, "SELL", 1, 1},
		{2, 2, 0, "SELL", 1, 1},
		{2, 3, 0, "BUY", 1, 1},
		{2, 3, 0, "other", 1, 1},
		{2, 3, 0, "SELL", -1, 1},
		{2, 3, 0, "SELL", 1, 0},
	} {
		if err := q.appendOrder(bad); err == nil || len(q.orders) != 1 || len(q.book.Asks) != 0 || q.bids != math.MaxInt64 {
			t.Errorf("accepted or mutated on %+v", bad)
		}
	}
}

func TestSupportQueueNeverIndexesRoundedAwayLots(t *testing.T) {
	var q Queue
	grid := testGrid(t, "0.01", 3, 1)
	q.reset("X", grid)
	if err := q.Add(QueueOrder{1, 11, 0, "BUY", 100, 51}); err != nil {
		t.Fatal(err)
	}
	// A tie of 0.05 rounds to zero at one output place.
	if err := q.Add(QueueOrder{2, 12, 0, "SELL", 101, 50}); err != ErrOutputPrecision {
		t.Fatalf("expected a reporting fault, got %v", err)
	}
	if q.bids != 51 || q.asks != 0 || len(q.book.Bids) != 1 || len(q.book.Asks) != 0 ||
		len(q.orders) != 1 || len(q.sources) != 1 || q.sources[11] != 1 || q.orders[1].Remaining != 51 {
		t.Fatalf("invalid row altered the prior queue: %+v", q)
	}
	if err := q.Add(QueueOrder{3, 13, 0, "SELL", 101, 51}); err != ErrOutputPrecision {
		t.Fatal("a later callback hid the reporting fault")
	}
}
