package main

import (
	"math"
	"testing"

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
