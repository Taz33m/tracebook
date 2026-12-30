package main

import (
	"encoding/json"
	"testing"
)

func TestSupportSnapshotPriority(t *testing.T) {
	one := Limit(1, -1, "1.3", "10")
	two := Limit(2, 0, "1.3", "1")
	books := []Book{
		{Symbol: "Y", Bids: []Resting{two, one}},
		{Symbol: "X", Asks: []Resting{one}}, // ID scope is per symbol.
	}
	s, err := newState(books)
	if err != nil || s.count != 3 || s.Books[0].Symbol != "X" || s.Books[1].Bids[0] != two {
		t.Fatal(s, err)
	}
	if books[0].Symbol != "Y" || books[0].Asks != nil {
		t.Fatal("modified engine-owned snapshot")
	}
	empty, err := newState(nil)
	raw, _ := json.Marshal(empty)
	if err != nil || string(raw) != `{"books":[]}` {
		t.Fatal(string(raw), err)
	}
}

func TestSupportInvalidSnapshots(t *testing.T) {
	one := Limit(1, -1, "1", "1")
	for _, books := range [][]Book{
		{{Symbol: "X"}, {Symbol: "X"}},
		{{Symbol: "X", Bids: []Resting{one}, Asks: []Resting{one}}},
		{{Symbol: "X", Bids: []Resting{Limit(1, -1, "1", "0")}}},
		{{Symbol: "X", Bids: []Resting{Limit(1, -1, "1.0", "1")}}},
		{{Symbol: "X", Bids: []Resting{{OrderID: 1, OrderType: "IOC"}}}},
		{{Symbol: "\xff"}}, {{}},
	} {
		if _, err := newState(books); err == nil {
			t.Errorf("accepted invalid snapshot %+v", books)
		}
	}
}
