package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"strconv"
	"strings"
)

// Grid is optional. Use it for engines with int64 lots and price ticks.
type Grid struct {
	tick         float64
	tickUnits    *big.Int
	tickPlaces   int
	nativePlaces int
	outputPlaces int
}

// Grid fixes the engine's native quantity scale independently of the host's
// requested precision. One native unit at six places is 0.000001.
func (c Config) Grid(nativePlaces int) (*Grid, error) {
	if err := c.validate(); err != nil {
		return nil, err
	}
	if nativePlaces < 0 || nativePlaces > 18 {
		return nil, errors.New("native places must be between 0 and 18")
	}
	tick, _ := strconv.ParseFloat(c.TickSize, 64) // checked by validate
	whole, frac, _ := strings.Cut(c.TickSize, ".")
	units, _ := new(big.Int).SetString(whole+frac, 10)
	return &Grid{
		tick: tick, tickUnits: units, tickPlaces: len(frac),
		nativePlaces: nativePlaces, outputPlaces: c.QuantityDecimalPlaces,
	}, nil
}

func power10(places int) int64 {
	scale := int64(1)
	for i := 0; i < places; i++ {
		scale *= 10
	}
	return scale
}

// QuantityUnits converts the original JSON token exactly, including exponents.
// Reject unsupported precision before calling the engine, even on replacement.
func (g *Grid) QuantityUnits(value json.Number) (int64, error) {
	// Bound exponents before allocating a rational. Any representable positive
	// lot count is safely inside binary64 range at all supported scales.
	f, err := value.Float64()
	if len(value) > 400 || !json.Valid([]byte(value)) || err != nil || !(f > 0) || math.IsInf(f, 0) {
		return 0, errors.New("quantity must be a positive finite number")
	}
	q, ok := new(big.Rat).SetString(value.String())
	if !ok {
		return 0, errors.New("invalid quantity")
	}
	q.Mul(q, big.NewRat(power10(g.nativePlaces), 1))
	if !q.IsInt() {
		return 0, fmt.Errorf("quantity requires more than %d native decimal places", g.nativePlaces)
	}
	if !q.Num().IsInt64() {
		return 0, errors.New("quantity exceeds int64 native lots")
	}
	return q.Num().Int64(), nil
}

func decimalText(digits string, places int) string {
	if places == 0 {
		return digits
	}
	if len(digits) <= places {
		digits = strings.Repeat("0", places+1-len(digits)) + digits
	}
	split := len(digits) - places
	return strings.TrimRight(strings.TrimRight(digits[:split]+"."+digits[split:], "0"), ".")
}

// Quantity rounds only reported fills and remainders, using ties to even.
// A nonpositive or rounded-away output will fail observation validation.
func (g *Grid) Quantity(units int64) string {
	if units < 0 {
		return ""
	}
	places := g.nativePlaces
	if places > g.outputPlaces {
		step := power10(places - g.outputPlaces)
		whole, rest := units/step, units%step
		if rest > step/2 || (rest == step/2 && whole%2 == 1) {
			whole++
		}
		units, places = whole, g.outputPlaces
	}
	return decimalText(strconv.FormatInt(units, 10), places)
}

// PriceTicks snaps at the binary64 boundary used for submitted prices.
// For example 1.015 / 0.01 falls just below a half tick.
func (g *Grid) PriceTicks(value json.Number) (int64, error) {
	price, err := value.Float64()
	if err != nil || !json.Valid([]byte(value)) || !(price > 0) {
		return 0, errors.New("price must be a positive finite number")
	}
	ticks := math.RoundToEven(price / g.tick)
	if ticks < 1 || ticks >= 1<<63 {
		return 0, errors.New("price snaps outside positive int64 ticks")
	}
	return int64(ticks), nil
}

// Price formats the actual native ticks times the exact negotiated decimal.
// The product can exceed int64, even though the tick count cannot.
func (g *Grid) Price(ticks int64) string {
	if ticks < 0 {
		return ""
	}
	units := new(big.Int).Mul(g.tickUnits, big.NewInt(ticks))
	return decimalText(units.String(), g.tickPlaces)
}

// ErrOutputPrecision indicates a reporting limitation, not a native refusal.
var ErrOutputPrecision = errors.New("quantity rounds to zero, increase quantity_decimal_places")

// Order converts a new submission or replacement before the first native
// mutation. For replace, pass the active order's price and REMAINING lots.
// The returned quantity is the replacement size, never a delta.
func (g *Grid) Order(e Event, priorPrice, priorRemaining int64) (int64, int64, error) {
	return g.order(e, priorPrice, priorRemaining, 1)
}

func (g *Grid) order(e Event, priorPrice, priorRemaining, minLots int64) (int64, int64, error) {
	switch e.Op {
	case "new":
		priorPrice, priorRemaining = 0, 0
	case "replace":
		if priorPrice <= 0 || priorRemaining <= 0 || (e.Price == "" && e.Quantity == "") {
			return 0, 0, errors.New("replacement needs an active limit and new price or quantity")
		}
	default:
		return 0, 0, errors.New("Grid.Order requires new or replace")
	}
	price, size := priorPrice, priorRemaining
	var err error
	if e.Op == "new" && e.OrderType == "MARKET" {
		price = 0
	} else if e.Op == "new" || e.Price != "" {
		price, err = g.PriceTicks(e.Price)
		if err != nil {
			return 0, 0, err
		}
	}
	if e.Op == "new" || e.Quantity != "" {
		size, err = g.QuantityUnits(e.Quantity)
		if err != nil {
			return 0, 0, err
		}
	}
	if size < minLots {
		return 0, 0, fmt.Errorf("order quantity below minimum of %d native lots", minLots)
	}
	if g.Quantity(size) == "0" {
		return 0, 0, ErrOutputPrecision
	}
	return price, size, nil
}
