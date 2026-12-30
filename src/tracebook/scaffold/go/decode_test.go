package main

import "testing"

func TestSupportDecodeConfig(t *testing.T) {
	c, err := parseConfig([]byte(`{"quantity_decimal_places":0,"tick_size":"0.125"}`))
	if err != nil || c.QuantityDecimalPlaces != 0 || c.TickSize != "0.125" || c.MatchingAlgorithm != "fifo" {
		t.Fatal(c, err)
	}
	for _, bad := range []string{
		`null`, `[]`, `{}` + "{}", `{"tick_size":"1"`, `{"tick_size":0.01}`,
		`{"quantity_decimal_places":null}`, `{"quantity_decimal_places":1.0}`,
		`{"tick_size":"1","tick_\u0073ize":"2"}`, `{"Tick_size":"1"}`,
		"{\"matching_algorithm\":\"\xff\"}",
	} {
		if _, err := parseConfig([]byte(bad)); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}
