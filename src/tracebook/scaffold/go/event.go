package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

const AnonymousOwner int64 = -1

// Event is the normalized host event. For replace, "" means the field was
// omitted. A supplied "0" is a change request that can be rejected by the engine.
type Event struct {
	Op, Symbol      string
	OrderID         uint64
	Side, OrderType string
	Price, Quantity json.Number
	Owner           int64
	TimestampNS     *uint64
}

func parseEvent(raw []byte) (Event, error) {
	e := Event{OrderType: "LIMIT", Owner: AnonymousOwner}
	err := readFields(raw, map[string]any{
		"op": &e.Op, "symbol": &e.Symbol, "order_id": &e.OrderID,
		"side": &e.Side, "order_type": &e.OrderType, "price": &e.Price,
		"quantity": &e.Quantity, "owner": &e.Owner, "timestamp_ns": &e.TimestampNS,
	}, "order_id", "side", "price", "quantity", "timestamp_ns")
	if err != nil {
		return Event{}, err
	}
	if e.Symbol == "" || strings.TrimSpace(e.Symbol) != e.Symbol {
		return Event{}, errors.New("symbol must be nonempty and trimmed")
	}
	if e.Op != "clear" && e.OrderID <= 0 {
		return Event{}, errors.New("order_id must be a positive uint64")
	}
	if e.Side != "" && e.Side != "BUY" && e.Side != "SELL" {
		return Event{}, errors.New("side must be BUY or SELL")
	}
	switch e.OrderType {
	case "LIMIT", "MARKET", "IOC", "FOK":
	default:
		return Event{}, errors.New("order_type must be LIMIT, MARKET, IOC or FOK")
	}
	for _, n := range []json.Number{e.Price, e.Quantity} {
		if n != "" {
			if _, err := n.Float64(); err != nil {
				return Event{}, fmt.Errorf("price and quantity must be finite: %w", err)
			}
		}
	}
	switch e.Op {
	case "new":
		if e.Side == "" || e.Quantity == "" {
			return Event{}, errors.New("new requires side and quantity")
		}
		if e.Price == "" {
			if e.OrderType != "MARKET" {
				return Event{}, errors.New("priced order requires price")
			}
			e.Price = "0"
		}
	case "reduce":
		if q, err := e.Quantity.Float64(); err != nil || q <= 0 {
			return Event{}, errors.New("reduce requires a positive quantity")
		}
	case "replace":
		if e.Price == "" && e.Quantity == "" {
			return Event{}, errors.New("replace requires price or quantity")
		}
	case "cancel", "clear":
	default:
		return Event{}, fmt.Errorf("unknown event op %q", e.Op)
	}
	return e, nil
}
