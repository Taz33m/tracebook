package main

// Drop this file into a generated project for the FIFO / NONE developer trial.
import (
	"fmt"
	"math"
	"strconv"
	"time"

	"github.com/intrepidkarthi/orderbook/pkg/matching"
	"github.com/intrepidkarthi/orderbook/pkg/types"
)

type bridge struct {
	grid  *Grid
	books map[string]*matching.Engine
}

func bind(c Config) Hooks {
	n := &bridge{books: make(map[string]*matching.Engine)}
	return Hooks{
		Identity: Identity{Name: "intrepidkarthi/orderbook", Version: "v0.26.0", Language: "Go"},
		Open: func() error {
			if c.MatchingAlgorithm != "fifo" || c.SelfTradePolicy != "NONE" {
				return fmt.Errorf("this trial requires FIFO and self-trade policy NONE")
			}
			var err error
			n.grid, err = c.Grid(6)
			return err
		},
		Submit: n.apply, Cancel: n.apply, Reduce: n.apply, Replace: n.apply,
		Clear: n.reset, Snapshot: n.snapshot,
	}
}

func (n *bridge) reset(e Event) (Result, error) {
	c := matching.DefaultConfig(e.Symbol)
	c.SelfTradePrevention = matching.STPAllow
	c.Clock = func() time.Time { return time.Unix(0, 0).UTC() }
	n.books[e.Symbol] = matching.NewEngine(c)
	return Applied(), nil
}

func (n *bridge) apply(e Event) (Result, error) {
	if e.Op == "new" && n.books[e.Symbol] == nil {
		n.reset(e)
	}
	book := n.books[e.Symbol]
	if book == nil {
		return Rejected(NotActive, "unknown symbol"), nil
	}

	// Correlate from the live native orders before the command removes makers.
	ids := make(map[int64]uint64)
	var active *types.Order
	resting := book.RestingOrders()
	for _, o := range resting {
		id, err := strconv.ParseUint(o.ClientOrderID, 10, 64)
		if err != nil {
			return Result{}, err
		}
		ids[o.ID] = id
		if id == e.OrderID {
			active = o
		}
	}
	if e.Op == "new" && active != nil {
		return Rejected(DuplicateID, "already active"), nil
	}
	if e.Op != "new" && active == nil {
		return Rejected(NotActive, "unknown order"), nil
	}

	code := InvalidOrder
	side, user := types.Side(e.Side), strconv.FormatInt(e.Owner, 10)
	var price, size int64
	if active != nil {
		side, user, price, size = active.Side, active.UserID, active.Price, active.RemainingQty
		switch e.Op {
		case "reduce":
			amount, err := n.grid.QuantityUnits(e.Quantity)
			if err != nil || amount > size {
				return Rejected(InvalidOrder, "invalid reduction"), nil
			}
			if amount < size {
				_, err = book.Reduce(active.ID, active.Quantity-amount, user)
				if err != nil {
					return Rejected(InvalidOrder, err.Error()), nil
				}
				return Applied(), nil
			}
			fallthrough
		case "cancel":
			if _, err := book.Cancel(active.ID, user); err != nil {
				return Rejected(InvalidCancel, err.Error()), nil
			}
			return Applied(), nil
		case "replace":
			code = InvalidReplacement
		}
	}

	kind, tif := types.OrderTypeLimit, types.TIFGoodTillCancel
	if e.Op == "new" {
		switch e.OrderType {
		case "MARKET":
			kind, tif = types.OrderTypeMarket, types.TIFImmediateOrCancel
		case "IOC":
			tif = types.TIFImmediateOrCancel
		case "FOK":
			tif = types.TIFFillOrKill
		}
	}
	price, size, err := n.grid.Order(e, price, size)
	if err == ErrOutputPrecision {
		return Result{}, err
	}
	if err != nil {
		return Rejected(code, err.Error()), nil
	}
	// Guard the native notional and side sum before Replace cancels its old order.
	if kind == types.OrderTypeLimit {
		if price > math.MaxInt64/size {
			return Rejected(code, "notional overflow"), nil
		}
		capacity := math.MaxInt64 - size
		for _, o := range resting {
			if o != active && o.Side == side {
				if o.RemainingQty > capacity {
					return Rejected(code, "side overflow"), nil
				}
				capacity -= o.RemainingQty
			}
		}
	}
	order, err := types.NewOrder(user, e.Symbol, side, kind, price, size, tif)
	if err != nil {
		return Rejected(code, err.Error()), nil
	}
	order.ClientOrderID = strconv.FormatUint(e.OrderID, 10)
	var result *matching.MatchResult
	if active == nil {
		result = book.Process(order)
	} else {
		result, err = book.Replace(active.ID, user, order)
		if err != nil {
			return Rejected(code, err.Error()), nil
		}
	}
	ids[order.ID] = e.OrderID
	var fills []Fill
	for _, tr := range result.Trades {
		fills = append(fills, Fill{
			Symbol: tr.Symbol, BuyOrderID: ids[tr.BuyOrderID], SellOrderID: ids[tr.SellOrderID],
			Price: n.grid.Price(tr.Price), Quantity: n.grid.Quantity(tr.Quantity),
		})
	}
	if result.Status == types.OrderStatusRejected {
		return Rejected(code, fmt.Sprint(result.RejectionReason), fills...), nil
	}
	return Applied(fills...), nil
}

func (n *bridge) snapshot() ([]Book, error) {
	var books []Book
	for symbol, native := range n.books {
		b := Book{Symbol: symbol}
		for _, o := range native.RestingOrders() {
			id, err := strconv.ParseUint(o.ClientOrderID, 10, 64)
			if err != nil {
				return nil, err
			}
			owner, err := strconv.ParseInt(o.UserID, 10, 64)
			if err != nil {
				return nil, err
			}
			if o.Type != types.OrderTypeLimit {
				return nil, fmt.Errorf("unexpected resting type %q", o.Type)
			}
			item := Limit(id, owner, n.grid.Price(o.Price), n.grid.Quantity(o.RemainingQty))
			switch o.Side {
			case types.SideBuy:
				b.Bids = append(b.Bids, item)
			case types.SideSell:
				b.Asks = append(b.Asks, item)
			default:
				return nil, fmt.Errorf("unexpected side %q", o.Side)
			}
		}
		books = append(books, b)
	}
	return books, nil
}
