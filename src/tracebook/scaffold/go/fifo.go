package main

import (
	"errors"
	"fmt"
	"io"
)

// FIFOMarket is optional for serial, in-process, integer FIFO engines.
// Execute receives checked instructions. Read must visit the actual live
// engine in matching priority on every call. Implement io.Closer if needed.
type FIFOMarket interface {
	Execute(Command) (Result, error)
	Read(*Queue) error
}

type market struct {
	FIFOMarket
	q        Queue
	observed bool
}

func (m *market) close() error {
	if closer, ok := m.FIFOMarket.(io.Closer); ok {
		return closer.Close()
	}
	return nil
}

func (m *market) observe(symbol string, grid *Grid) (Book, error) {
	m.observed = false
	m.q.reset(symbol, grid)
	err := m.Read(&m.q)
	if err == nil {
		err = m.q.fault
	}
	if err != nil {
		return Book{}, fmt.Errorf("read %q: %w", symbol, err)
	}
	book := m.q.book
	m.q.book = Book{} // keep only identifier lookups and native totals
	m.observed = true
	return book, nil
}

// BindFIFO creates one fresh market per symbol. Only use it when no native
// mutation can occur between requests (including background expiries).
func BindFIFO(c Config, id Identity, nativePlaces int, create func(string) (FIFOMarket, error)) Hooks {
	markets := make(map[string]*market)
	var grid *Grid
	open := func() error {
		if c.MatchingAlgorithm != "fifo" || c.SelfTradePolicy != "NONE" {
			return errors.New("this binding requires FIFO and self-trade policy NONE")
		}
		var err error
		grid, err = c.Grid(nativePlaces)
		return err
	}
	apply := func(e Event) (Result, error) {
		m := markets[e.Symbol]
		if e.Op == "clear" || m == nil {
			if e.Op != "clear" && e.Op != "new" {
				return Rejected(NotActive, "unknown symbol"), nil
			}
			if m != nil {
				delete(markets, e.Symbol)
				if err := m.close(); err != nil {
					return Result{}, err
				}
			}
			native, err := create(e.Symbol)
			if err != nil {
				return Result{}, err
			}
			m = &market{FIFOMarket: native}
			markets[e.Symbol] = m
			if e.Op == "clear" {
				return Applied(), nil
			}
		}
		if !m.observed {
			if _, err := m.observe(e.Symbol, grid); err != nil {
				return Result{}, err
			}
		}
		command, refusal, err := m.q.prepare(e)
		if err != nil {
			return Result{}, err
		}
		if refusal != nil {
			return *refusal, nil
		}
		m.observed = false
		return m.Execute(command)
	}
	snapshot := func() ([]Book, error) {
		books := make([]Book, 0, len(markets))
		for symbol, m := range markets {
			book, err := m.observe(symbol, grid)
			if err != nil {
				return nil, err
			}
			books = append(books, book)
		}
		return books, nil
	}
	closeMarkets := func() error {
		var err error
		for _, m := range markets {
			err = errors.Join(err, m.close())
		}
		return err
	}
	return Hooks{
		Identity: id, Open: open, Close: closeMarkets, Snapshot: snapshot,
		Submit: apply, Cancel: apply, Reduce: apply, Replace: apply, Clear: apply,
	}
}
