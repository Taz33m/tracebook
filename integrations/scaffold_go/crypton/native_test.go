package main

import (
	"testing"

	m "github.com/cryptonstudio/crypton-matching-engine/matching"
)

func TestNativeCallbackFaults(t *testing.T) {
	var b bridge
	b.book = new(m.OrderBook)
	price, qty, quote := m.NewUint(step), m.NewUint(2*step), m.NewUint(2)
	maker := m.OrderUpdate{ID: 1, Quantity: qty, QuoteQuantity: quote}
	taker := m.OrderUpdate{ID: 2, Quantity: qty, QuoteQuantity: quote}
	var q Queue
	q.reset("X", testGrid(t, "0.01", 6, 12))
	if err := q.Add(QueueOrder{1, 1, 7, "BUY", 1, 2}); err != nil {
		t.Fatal(err)
	}
	b.command = Command{Event: Event{Symbol: "X", OrderID: 2, Side: "SELL"}, queue: &q}
	b.OnExecuteTrade(b.book, maker, taker, price, qty, quote)
	if b.fault != nil || len(b.fills) != 1 {
		t.Fatalf("valid callback failed: %v, %+v", b.fault, b.fills)
	}
	for _, tc := range []struct {
		name         string
		maker, taker m.OrderUpdate
	}{
		{"maker size", m.OrderUpdate{ID: 1, Quantity: qty.Add64(1), QuoteQuantity: quote}, taker},
		{"maker quote", m.OrderUpdate{ID: 1, Quantity: qty, QuoteQuantity: quote.Add64(1)}, taker},
		{"taker size", maker, m.OrderUpdate{ID: 2, Quantity: qty.Add64(1), QuoteQuantity: quote}},
		{"taker quote", maker, m.OrderUpdate{ID: 2, Quantity: qty, QuoteQuantity: quote.Add64(1)}},
	} {
		b.fault, b.fills = nil, nil
		b.OnExecuteTrade(b.book, tc.maker, tc.taker, price, qty, quote)
		if b.fault == nil || len(b.fills) != 0 {
			t.Errorf("accepted inconsistent %s", tc.name)
		}
	}
	b.fault = nil
	b.OnExecuteTrade(new(m.OrderBook), maker, taker, price, qty, quote)
	if b.fault == nil {
		t.Fatal("accepted callback for another symbol")
	}
}

func TestNativeUintNeverDropsHighBitsOrPartialLots(t *testing.T) {
	var b bridge
	if b.units(m.NewUint(bound*step)) != bound || b.fault != nil {
		t.Fatal("rejected exact upper bound")
	}
	for _, bad := range []m.Uint{m.NewZeroUint(), m.NewUint(step + 1),
		m.NewUint((bound + 1) * step), m.NewUint(1 << 63).Mul64(2).Add64(step)} {
		b.fault = nil
		if b.units(bad) != 0 || b.fault == nil {
			t.Fatalf("accepted out-of-domain native amount %v", bad)
		}
	}
}
