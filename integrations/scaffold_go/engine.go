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

type bridge struct{ *matching.Engine }

func bind(c Config) Hooks {
	id := Identity{Name: "intrepidkarthi/orderbook", Version: "v0.26.0", Language: "Go"}
	return BindFIFO(c, id, 6, func(symbol string) (FIFOMarket, error) {
		cfg := matching.DefaultConfig(symbol)
		cfg.SelfTradePrevention = matching.STPAllow
		cfg.Clock = func() time.Time { return time.Unix(0, 0).UTC() }
		return bridge{matching.NewEngine(cfg)}, nil
	})
}

func (b bridge) Execute(c Command) (Result, error) {
	user := strconv.FormatInt(c.Owner, 10)
	activeID := int64(c.Active.NativeID)
	switch c.Op {
	case "reduce":
		if c.Lots < c.Active.Remaining {
			o, ok := b.Book().Get(activeID)
			if !ok || o.RemainingQty != c.Active.Remaining || o.UserID != user {
				return Result{}, fmt.Errorf("active order %d changed between requests", activeID)
			}
			if _, err := b.Reduce(activeID, o.Quantity-c.Lots, user); err != nil {
				return Rejected(InvalidOrder, err.Error()), nil
			}
			return Applied(), nil
		}
		fallthrough
	case "cancel":
		if _, err := b.Cancel(activeID, user); err != nil {
			return Rejected(c.RejectionCode(), err.Error()), nil
		}
		return Applied(), nil
	}

	kind, tif := types.OrderTypeLimit, types.TIFGoodTillCancel
	switch c.OrderType {
	case "MARKET":
		kind, tif = types.OrderTypeMarket, types.TIFImmediateOrCancel
	case "IOC":
		tif = types.TIFImmediateOrCancel
	case "FOK":
		tif = types.TIFFillOrKill
	}
	code := c.RejectionCode()
	if kind == types.OrderTypeLimit && (c.Ticks > math.MaxInt64/c.Lots || c.Lots > c.Room) {
		return Rejected(code, "native notional or side overflow"), nil
	}
	o, err := types.NewOrder(user, c.Symbol, types.Side(c.Side), kind, c.Ticks, c.Lots, tif)
	if err != nil {
		return Rejected(code, err.Error()), nil
	}
	o.ClientOrderID = strconv.FormatUint(c.OrderID, 10)
	var result *matching.MatchResult
	if c.Op == "replace" {
		result, err = b.Replace(activeID, user, o)
		if err != nil {
			return Rejected(code, err.Error()), nil
		}
	} else {
		result = b.Process(o)
	}
	var fills []Fill
	for _, tr := range result.Trades {
		if tr.Symbol != c.Symbol {
			return Result{}, fmt.Errorf("unexpected native trade symbol %q", tr.Symbol)
		}
		f, err := c.Fill(uint64(o.ID), uint64(tr.BuyOrderID), uint64(tr.SellOrderID), tr.Price, tr.Quantity)
		if err != nil {
			return Result{}, err
		}
		fills = append(fills, f)
	}
	if result.Status == types.OrderStatusRejected {
		return Rejected(code, fmt.Sprint(result.RejectionReason), fills...), nil
	}
	return Applied(fills...), nil
}

func (b bridge) Read(q *Queue) error {
	// In-process single writer. Consume borrowed native pointers immediately.
	for _, o := range b.Book().Orders() {
		id, err := strconv.ParseUint(o.ClientOrderID, 10, 64)
		if err != nil {
			return err
		}
		owner, err := strconv.ParseInt(o.UserID, 10, 64)
		if err != nil {
			return err
		}
		if o.Type != types.OrderTypeLimit || !o.IsActive() || o.ID <= 0 || o.Symbol != b.Book().Symbol() {
			return fmt.Errorf("invalid native resting order %d", o.ID)
		}
		if err := q.Add(QueueOrder{id, uint64(o.ID), owner, string(o.Side), o.Price, o.RemainingQty}); err != nil {
			return err
		}
	}
	return nil
}
