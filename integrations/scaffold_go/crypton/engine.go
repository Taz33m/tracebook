package main

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	m "github.com/cryptonstudio/crypton-matching-engine/matching"
)

// Encode one price tick and one lot as one native micro-unit each.
// The largest possible product is 10^36, below the native uint128 limit.
const step, bound = 1_000_000, 1_000_000_000_000

type bridge struct {
	engine  *m.Engine
	book    *m.OrderBook
	owners  map[uint64]int64 // Crypton does not store account identity
	command Command
	fills   []Fill
	fault   error
}

func bind(c Config) Hooks {
	id := Identity{Name: "cryptonstudio/crypton-matching-engine", Version: "v0.3.11", Language: "Go"}
	return BindFIFO(c, id, 6, func(symbol string) (FIFOMarket, error) {
		b := &bridge{owners: make(map[uint64]int64)}
		b.engine = m.NewEngine(b, false) // synchronous event callbacks
		limits := m.Limits{Min: m.NewUint(step), Max: m.NewUint(bound * step), Step: m.NewUint(step)}
		s := m.NewSymbolWithLimits(1, symbol, limits, limits)
		var err error
		b.book, err = b.engine.AddOrderBook(s, m.NewZeroUint(), m.StopPriceModeConfig{})
		if err != nil {
			return nil, err
		}
		b.engine.EnableMatching()
		return b, nil
	})
}

func (b *bridge) Close() error {
	b.engine.Stop(false)
	return nil
}

func (b *bridge) Execute(c Command) (Result, error) {
	if c.OrderType != "LIMIT" {
		return Result{}, fmt.Errorf("Crypton trial supports LIMIT only, received %s", c.OrderType)
	}
	if c.Ticks > bound || c.Lots > bound {
		return Rejected(c.RejectionCode(), "trial tick or lot bound exceeded"), nil
	}
	p, q := m.NewUint(uint64(c.Ticks)*step), m.NewUint(uint64(c.Lots)*step)
	b.command, b.fills, b.fault = c, nil, nil
	var err error
	switch c.Op {
	case "new":
		side, direction := m.OrderSideBuy, m.OrderDirectionOpen
		if c.Side == "SELL" {
			side, direction = m.OrderSideSell, m.OrderDirectionClose
		}
		order := m.NewLimitOrder(1, c.OrderID, side, direction, m.OrderTimeInForceGTC, p, q, m.NewMaxUint(), m.NewMaxUint())
		err = b.engine.AddOrder(order)
	case "replace":
		err = b.engine.ReplaceOrder(1, c.OrderID, c.OrderID, p, q)
	case "reduce":
		err = b.engine.ReduceOrder(1, c.OrderID, q)
	case "cancel":
		err = b.engine.DeleteOrder(1, c.OrderID)
	}
	// A task error can follow partial mutation. Never call it a refusal.
	if err != nil || b.fault != nil {
		return Result{}, errors.Join(err, b.fault)
	}
	return Applied(b.fills...), nil
}

func (b *bridge) units(v m.Uint) int64 {
	n := v.ToUint128()
	if n.Hi != 0 || n.Lo%step != 0 || n.Lo > bound*step || n.Lo == 0 {
		b.fault = fmt.Errorf("unrepresentable native price or size %v", v)
		return 0
	}
	return int64(n.Lo / step)
}

func (b *bridge) OnExecuteTrade(book *m.OrderBook, maker, taker m.OrderUpdate, price, qty, quote m.Uint) {
	if book != b.book || maker.Quantity != qty || taker.Quantity != qty ||
		maker.QuoteQuantity != quote || taker.QuoteQuantity != quote {
		b.fault = errors.New("trade callback disagrees with order updates or market")
		return
	}
	c := b.command
	buy, sell := maker.ID, taker.ID
	if c.Side == "BUY" {
		buy, sell = sell, buy
	}
	f, err := c.Fill(c.OrderID, buy, sell, b.units(price), b.units(qty))
	if err != nil {
		b.fault = err
		return
	}
	b.fills = append(b.fills, f)
}

func (b *bridge) OnAddOrder(_ *m.OrderBook, o *m.Order)                     { b.owners[o.ID()] = b.command.Owner }
func (b *bridge) OnDeleteOrder(_ *m.OrderBook, o *m.Order)                  { delete(b.owners, o.ID()) }
func (b *bridge) OnError(_ *m.OrderBook, err error)                         { b.fault = err }
func (*bridge) OnAddOrderBook(*m.OrderBook)                                 {}
func (*bridge) OnUpdateOrderBook(*m.OrderBook)                              {}
func (*bridge) OnDeleteOrderBook(*m.OrderBook)                              {}
func (*bridge) OnActivateOrder(*m.OrderBook, *m.Order)                      {}
func (*bridge) OnUpdateOrder(*m.OrderBook, *m.Order)                        {}
func (*bridge) OnAddPriceLevel(*m.OrderBook, m.PriceLevelUpdate)            {}
func (*bridge) OnUpdatePriceLevel(*m.OrderBook, m.PriceLevelUpdate)         {}
func (*bridge) OnDeletePriceLevel(*m.OrderBook, m.PriceLevelUpdate)         {}
func (*bridge) OnExecuteOrder(*m.OrderBook, uint64, m.Uint, m.Uint, m.Uint) {}

// Enumerate distinct native prices using the live ID lookup. Ranking levels
// must leave each native queue untouched, even after partial fills.
func (b *bridge) Read(q *Queue) error {
	if len(b.owners) != b.book.Size() {
		return errors.New("owner metadata disagrees with native order count")
	}
	levels := make(map[int64]bool)
	for id := range b.owners {
		o := b.book.Order(id)
		if o == nil || o.ID() != id || !o.IsLimit() {
			return fmt.Errorf("invalid live order %d", id)
		}
		price := b.units(o.Price())
		if o.IsBuy() {
			price = -price
		}
		levels[price] = true
	}
	prices := make([]int64, 0, len(levels))
	for p := range levels {
		prices = append(prices, p)
	}
	slices.Sort(prices)
	seen := 0
	for _, p := range prices {
		get, side := b.book.GetAsk, m.OrderSideSell
		if p < 0 {
			get, side, p = b.book.GetBid, m.OrderSideBuy, -p
		}
		node := get(m.NewUint(uint64(p) * step))
		if node == nil {
			return fmt.Errorf("missing live price %d", p)
		}
		for it := node.Value().Iterator(); it.Next(); {
			o := it.Current().Value
			owner, ok := b.owners[o.ID()]
			if !ok || b.book.Order(o.ID()) != o || o.Side() != side || b.units(o.Price()) != p {
				return fmt.Errorf("inconsistent native queue at order %d", o.ID())
			}
			row := QueueOrder{o.ID(), o.ID(), owner, strings.ToUpper(side.String()), p, b.units(o.RestQuantity())}
			if err := q.Add(row); err != nil {
				return err
			}
			seen++
		}
	}
	if seen != b.book.Size() {
		return errors.New("incomplete native queue enumeration")
	}
	return b.fault
}
