package main

import (
	"encoding/json"
	"math"
	"testing"
)

func testGrid(t *testing.T, tick string, native, output int) *Grid {
	t.Helper()
	c := defaultConfig()
	c.TickSize, c.QuantityDecimalPlaces = tick, output
	g, err := c.Grid(native)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestSupportExactLots(t *testing.T) {
	g := testGrid(t, "0.01", 6, 0)
	for value, want := range map[json.Number]int64{
		"0.000001": 1, "2.50e-5": 25, "2.3000000": 2300000,
		"9223372036854.775807": math.MaxInt64,
	} {
		got, err := g.QuantityUnits(value)
		if err != nil || got != want {
			t.Errorf("QuantityUnits(%s) = %d, %v, want %d", value, got, err, want)
		}
	}
	for _, value := range []json.Number{
		"", "NaN", "0", "-1", "0.0000001", "9223372036854.775808",
		"1.00000000000000000000000001", "1e-99999999", "3/2", "1_2",
	} {
		if _, err := g.QuantityUnits(value); err == nil {
			t.Errorf("accepted quantity %q", value)
		}
	}
	for _, places := range []int{-1, 19} {
		if _, err := defaultConfig().Grid(places); err == nil {
			t.Errorf("accepted %d native places", places)
		}
	}
}

func TestSupportQuantityReporting(t *testing.T) {
	for _, tc := range []struct {
		native, output int
		lots           int64
		want           string
	}{
		{6, 0, 2500000, "2"}, {6, 0, 3500000, "4"},
		{3, 2, 995, "1"}, {3, 2, 985, "0.98"}, {3, 2, 1, "0"},
		{6, 18, 10000000, "10"}, {6, 18, 200000, "0.2"},
		{18, 18, math.MaxInt64, "9.223372036854775807"},
		{18, 1, math.MaxInt64, "9.2"},
	} {
		g := testGrid(t, "0.01", tc.native, tc.output)
		if got := g.Quantity(tc.lots); got != tc.want {
			t.Errorf("Quantity(%+v) = %q", tc, got)
		}
	}
}

func TestSupportPriceBoundary(t *testing.T) {
	for _, tc := range []struct {
		tick   string
		input  json.Number
		ticks  int64
		output string
	}{
		{"0.01", "1.015", 101, "1.01"},
		{"0.5", "1.25", 2, "1"},
		{"0.5", "1.75", 4, "2"},
		{"0.000000000000000001", "1", 999999999999999872, "0.999999999999999872"},
		{"1000", "1e21", 1000000000000000000, "1000000000000000000000"},
	} {
		g := testGrid(t, tc.tick, 6, 12)
		ticks, err := g.PriceTicks(tc.input)
		if err != nil || ticks != tc.ticks || g.Price(ticks) != tc.output {
			t.Errorf("PriceTicks(%+v) = %d, %v, reported %q", tc, ticks, err, g.Price(ticks))
		}
	}
	g := testGrid(t, "1", 6, 12)
	for _, bad := range []json.Number{"", "NaN", "0.5", "-1", "9223372036854775808", "1e999"} {
		if _, err := g.PriceTicks(bad); err == nil {
			t.Errorf("accepted price %q", bad)
		}
	}
}

func TestSupportOrderConversion(t *testing.T) {
	g := testGrid(t, "0.01", 6, 6)
	for _, tc := range []struct {
		e           Event
		price, size int64
	}{
		{Event{Op: "new", OrderType: "MARKET", Quantity: "0.11"}, 0, 110000},
		{Event{Op: "new", OrderType: "IOC", Price: "1.015", Quantity: "2.5"}, 101, 2500000},
		{Event{Op: "replace", Price: "1.25"}, 125, 990000},
		{Event{Op: "replace", Quantity: "0.2"}, 100, 200000},
	} {
		price, size, err := g.Order(tc.e, 100, 990000)
		if err != nil || price != tc.price || size != tc.size {
			t.Errorf("Order(%+v) = %d, %d, %v", tc.e, price, size, err)
		}
	}
	for _, e := range []Event{
		{Op: "reduce", Quantity: "1"}, {Op: "new", Price: "3"}, {Op: "replace"},
		{Op: "replace", Price: "0"}, {Op: "replace", Price: "1", Quantity: "1.0000001"},
	} {
		if price, size, err := g.Order(e, 100, 990000); err == nil || price != 0 || size != 0 {
			t.Errorf("unsafe conversion of %+v: %d, %d, %v", e, price, size, err)
		}
	}
}

func TestSupportDoNotMutateBeforeRoundingOrUnitChecks(t *testing.T) {
	g := testGrid(t, "0.01", 6, 0)
	for _, op := range []string{"new", "replace"} {
		for _, size := range []json.Number{"0.000001", "0.5"} {
			p, q, err := g.Order(Event{Op: op, Price: "100", Quantity: size}, 100, 2000000)
			if err != ErrOutputPrecision || p != 0 || q != 0 {
				t.Fatal(p, q, err)
			}
		}
		for _, bad := range []Event{{Op: op, Price: "0.004", Quantity: "2"}, {Op: op, Price: "100", Quantity: "0"}} {
			if _, _, err := g.Order(bad, 100, 2000000); err == nil || err == ErrOutputPrecision {
				t.Fatal(bad, err)
			}
		}
	}
}
