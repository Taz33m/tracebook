package main

import (
	"errors"
	"fmt"
	"regexp"
	"unicode/utf8"
)

type Fill struct {
	Symbol      string `json:"symbol"`
	BuyOrderID  uint64 `json:"buy_order_id"`
	SellOrderID uint64 `json:"sell_order_id"`
	Price       string `json:"price"`
	Quantity    string `json:"quantity"`
}

type outcome struct {
	Status  string  `json:"status"`
	Reason  *string `json:"reason"`
	Message *string `json:"message"`
}

// Result reports one native decision. Never translate a missing engine
// capability, transport failure or unmapped native ID into an order rejection.
type Result struct {
	Outcome outcome
	Trades  []Fill
}

func Applied(fills ...Fill) Result {
	return Result{Outcome: outcome{Status: "applied"}, Trades: fills}
}

func Rejected(reason, message string, fills ...Fill) Result {
	return Result{
		Outcome: outcome{Status: "rejected", Reason: &reason, Message: &message},
		Trades:  fills,
	}
}

const (
	NotActive          = "ORDER_NOT_ACTIVE"
	DuplicateID        = "DUPLICATE_ORDER_ID"
	InvalidReplacement = "INVALID_REPLACEMENT"
	InvalidCancel      = "INVALID_CANCEL"
	InvalidOrder       = "INVALID_ORDER"
)

var (
	positiveText = regexp.MustCompile(`^(0|[1-9][0-9]*)(\.[0-9]*[1-9])?$`)
	reasonCode   = regexp.MustCompile(`^[A-Z][A-Z0-9_]*$`)
)

func positive(value, field string) error {
	if value == "0" {
		return fmt.Errorf("%s is zero after reporting, check quantity_decimal_places and native units", field)
	}
	if len(value) > 400 || !positiveText.MatchString(value) {
		return fmt.Errorf("%s must be a canonical positive decimal, got %q", field, value)
	}
	return nil
}

func (r Result) validate() error {
	switch o := r.Outcome; o.Status {
	case "applied":
		if o.Reason != nil {
			return errors.New("applied decision has a rejection reason")
		}
	case "rejected":
		if len(r.Trades) != 0 {
			return errors.New("rejected command reported executions")
		}
		if o.Reason == nil || !reasonCode.MatchString(*o.Reason) {
			return errors.New("rejected decision requires an uppercase reason code")
		}
	default:
		return errors.New("engine.go must return Applied(...), Rejected(...) or an error")
	}
	for i, f := range r.Trades {
		if f.Symbol == "" || !utf8.ValidString(f.Symbol) || f.BuyOrderID <= 0 || f.SellOrderID <= 0 {
			return fmt.Errorf("fill %d requires a symbol and positive source IDs", i)
		}
		if err := positive(f.Price, "price"); err != nil {
			return fmt.Errorf("fill %d: %w", i, err)
		}
		if err := positive(f.Quantity, "quantity"); err != nil {
			return fmt.Errorf("fill %d: %w", i, err)
		}
	}
	return nil
}
