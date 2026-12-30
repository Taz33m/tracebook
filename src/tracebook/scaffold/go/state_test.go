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

// Golden vectors come from tracebook.conformance.model.BookState.digest().
func TestSupportCanonicalDigest(t *testing.T) {
	for _, tc := range []struct {
		books []Book
		hash  string
	}{
		{nil, "dd8681e973bdf802edf26260297e68e24cdbd75c782c90bbaaaddd401df51090"},
		{
			[]Book{{Symbol: "TEST", Bids: []Resting{Limit(10, 7, "100", "2")}}},
			"18de97d9cb98a7ca4dbc2215a748f7fded7607f05782a33338fcc6f6f0b91c62",
		},
		{
			[]Book{{
				Symbol: "a&<>☺😀\n\u2028\u2029\\u2028\\\u2029",
				Asks:   []Resting{Limit(9007199254740993, -1, "123.4", "0.05")},
			}},
			"66fb43e5a02f9058a123b3b7d1b899545c872554b8b63d5d99c24a2f2a101814",
		},
	} {
		s, err := newState(tc.books)
		if err != nil {
			t.Fatal(err)
		}
		if got, err := s.digest(); err != nil || got != tc.hash {
			t.Errorf("%+v hash = %s, %v, want %s", tc.books, got, err, tc.hash)
		}
	}
}
