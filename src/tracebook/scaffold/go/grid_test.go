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
