package main

import (
	"errors"
	"fmt"
	"sort"
	"unicode/utf8"
)

// Keep JSON fields in lexicographic order for state hashing.
type Resting struct {
	OrderID           uint64 `json:"order_id"`
	OrderType         string `json:"order_type"`
	Owner             int64  `json:"owner"`
	Price             string `json:"price"`
	RemainingQuantity string `json:"remaining_quantity"`
}

func Limit(id uint64, owner int64, price, remaining string) Resting {
	return Resting{OrderID: id, Owner: owner, OrderType: "LIMIT", Price: price, RemainingQuantity: remaining}
}

// Book preserves native priority within each side. Include empty symbols in
// snapshots after their last order leaves or the host clears the symbol.
type Book struct {
	Asks   []Resting `json:"asks"`
	Bids   []Resting `json:"bids"`
	Symbol string    `json:"symbol"`
}

type bookState struct {
	Books []Book `json:"books"`
	count int
}

func newState(books []Book) (bookState, error) {
	// Sort a copy, leaving native slices and queue order untouched.
	state := bookState{Books: append([]Book{}, books...)}
	sort.Slice(state.Books, func(i, j int) bool {
		return state.Books[i].Symbol < state.Books[j].Symbol
	})
	for i := range state.Books {
		b := &state.Books[i]
		if b.Symbol == "" || !utf8.ValidString(b.Symbol) {
			return bookState{}, errors.New("snapshot requires a nonempty UTF-8 symbol")
		}
		if i > 0 && state.Books[i-1].Symbol == b.Symbol {
			return bookState{}, fmt.Errorf("duplicate symbol %q", b.Symbol)
		}
		if b.Bids == nil {
			b.Bids = []Resting{}
		}
		if b.Asks == nil {
			b.Asks = []Resting{}
		}
		seen := make(map[uint64]bool)
		for _, side := range [][]Resting{b.Bids, b.Asks} {
			for _, order := range side {
				id := order.OrderID
				if id <= 0 || seen[id] || order.OrderType != "LIMIT" {
					return bookState{}, fmt.Errorf("%q: expected unique positive LIMIT source ID, got %+v", b.Symbol, order)
				}
				seen[id] = true
				if err := positive(order.Price, "price"); err != nil {
					return bookState{}, fmt.Errorf("%q order %d: %w", b.Symbol, id, err)
				}
				if err := positive(order.RemainingQuantity, "remaining_quantity"); err != nil {
					return bookState{}, fmt.Errorf("%q order %d: %w", b.Symbol, id, err)
				}
				state.count++
			}
		}
	}
	return state, nil
}
