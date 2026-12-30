package main

import (
	"errors"
	"math"
	"strconv"
)

// Config contains the host's requested matching semantics. Reject unsupported
// profiles when opening the native engine rather than falling back to defaults.
type Config struct {
	MatchingAlgorithm     string `json:"matching_algorithm"`
	TickSize              string `json:"tick_size"`
	SelfTradePolicy       string `json:"self_trade_policy"`
	QuantityDecimalPlaces int    `json:"quantity_decimal_places"`
}

func defaultConfig() Config {
	return Config{
		MatchingAlgorithm: "fifo", TickSize: "0.01",
		SelfTradePolicy: "NONE", QuantityDecimalPlaces: 12,
	}
}

func (c Config) validate() error {
	if c.MatchingAlgorithm != "fifo" && c.MatchingAlgorithm != "pro_rata" {
		return errors.New("matching_algorithm must be fifo or pro_rata")
	}
	switch c.SelfTradePolicy {
	case "NONE", "CANCEL_RESTING", "CANCEL_INCOMING":
	default:
		return errors.New("self_trade_policy must be NONE, CANCEL_RESTING or CANCEL_INCOMING")
	}
	if c.QuantityDecimalPlaces < 0 || c.QuantityDecimalPlaces > 18 {
		return errors.New("quantity_decimal_places must be between 0 and 18")
	}
	tick, err := strconv.ParseFloat(c.TickSize, 64)
	if err != nil || !(tick > 0) || math.IsInf(tick, 0) ||
		strconv.FormatFloat(tick, 'f', -1, 64) != c.TickSize {
		return errors.New("tick_size must be a canonical positive finite decimal string")
	}
	return nil
}
