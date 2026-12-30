package main

import (
	"testing"

	ob "github.com/geseq/orderbook"
)

// Same bids and final sell as checks/extended/smaller-replace.jsonl.
// Direct amendment is the negative control. Neither path repairs native order.
func TestSamePriceDecrease(t *testing.T) {
	for _, tc := range []struct {
		name          string
		first, second uint64
	}{{"direct-amend", 1, 2}, {"replacement", 2, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			b := &marketBridge{owners: make(map[uint64]int64)}
			b.book = ob.NewOrderBook(b, ob.WithOrderPoolSize(64), ob.WithOrderQueuePoolSize(64))
			m := market{FIFOMarket: b}
			g := testGrid(t, "0.01", 12, 12)
			apply := func(event Event) (Result, Book) {
				t.Helper()
				event.Symbol, event.OrderType = "TEST", "LIMIT"
				if _, err := m.observe("TEST", g); err != nil {
					t.Fatal(err)
				}
				c, r, err := m.q.prepare(event)
				if err != nil || r != nil {
					t.Fatalf("invalid input: %+v %v", r, err)
				}
				var result Result
				if tc.name == "direct-amend" && event.Op == "replace" {
					b.c, b.notice = c, nil
					b.token++
					b.book.AmendOrder(b.token, c.OrderID, native(c.Lots), native(c.Ticks))
					err = b.check(ob.MsgAmendOrder, ob.Accepted, c.Lots)
				} else {
					result, err = b.Execute(c)
					if result.Outcome.Status != "applied" {
						t.Fatalf("unexpected decision: %+v, %v", result, err)
					}
				}
				if err != nil {
					t.Fatal(err)
				}
				book, err := m.observe("TEST", g)
				if err != nil {
					t.Fatal(err)
				}
				return result, book
			}
			apply(Event{Op: "new", OrderID: 1, Side: "BUY", Price: "100", Quantity: "4", Owner: 1})
			apply(Event{Op: "new", OrderID: 2, Side: "BUY", Price: "100", Quantity: "2", Owner: 2})
			_, book := apply(Event{Op: "replace", OrderID: 1, Quantity: "1"})
			if len(book.Bids) != 2 || book.Bids[0].OrderID != tc.first || book.Bids[1].OrderID != tc.second {
				t.Fatalf("unexpected native priority %+v", book)
			}
			result, _ := apply(Event{Op: "new", OrderID: 3, Side: "SELL", Price: "100", Quantity: "2", Owner: 3})
			if len(result.Trades) == 0 || result.Trades[0].BuyOrderID != tc.first {
				t.Fatalf("executions disagree with native queue: %+v", result)
			}
			t.Logf("first bid %d, first fill buyer %d", book.Bids[0].OrderID, result.Trades[0].BuyOrderID)
		})
	}
}
