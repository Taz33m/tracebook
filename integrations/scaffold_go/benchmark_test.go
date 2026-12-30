package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"testing"
)

// Keep book size constant. Time the binding, engine, snapshot, validation,
// digest and full observation encoding. Exclude setup, parsing and pipe I/O.
func BenchmarkObserveReplace(b *testing.B) {
	for _, size := range [][2]int{{32, 1}, {512, 1}, {512, 512}} {
		count, levels := size[0], size[1]
		b.Run(fmt.Sprintf("orders=%d/levels=%d", count, levels), func(b *testing.B) {
			h := bind(defaultConfig())
			if err := h.open(); err != nil {
				b.Fatal(err)
			}
			if h.Close != nil {
				b.Cleanup(func() {
					if err := h.Close(); err != nil {
						b.Fatal(err)
					}
				})
			}
			e := Event{Op: "new", Side: "BUY", Owner: 7, Symbol: "X", OrderType: "LIMIT", Quantity: "1"}
			for i := 1; i <= count; i++ {
				e.OrderID = uint64(i)
				e.Price = json.Number(strconv.Itoa(100 + (i-1)%levels))
				if r, err := h.apply(e); err != nil || r.Outcome.Status != "applied" {
					b.Fatalf("seed %d: %+v %v", i, r, err)
				}
				if s, err := h.state(); err != nil || s.count != i {
					b.Fatalf("seed %d: got %d orders, %v", i, s.count, err)
				}
			}
			e = Event{Op: "replace", Symbol: "X", OrderID: 1, Quantity: "2"}
			var buf bytes.Buffer
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if i%2 == 0 {
					e.Quantity = "2"
				} else {
					e.Quantity = "1"
				}
				buf.Reset()
				if err := observe(&buf, h, e, uint64(count+i+1)); err != nil {
					b.Fatal(err)
				}
				if !bytes.Contains(buf.Bytes(), []byte(`"status":"applied"`)) {
					b.Fatal(buf.String())
				}
			}
			b.StopTimer()
			s, err := h.state()
			if err != nil || len(s.Books) != 1 || s.count != count || len(s.Books[0].Bids) != count ||
				s.Books[0].Bids[count-1] != Limit(1, 7, "100", e.Quantity.String()) {
				b.Fatalf("replacement lost size, ID, owner or queue priority: %+v %v", s, err)
			}
		})
	}
}
