package main

import "testing"

func TestSupportConfig(t *testing.T) {
	c := defaultConfig()
	if err := c.validate(); err != nil {
		t.Fatal(err)
	}
	c.MatchingAlgorithm = "pro_rata"
	c.SelfTradePolicy = "CANCEL_INCOMING"
	c.QuantityDecimalPlaces = 0
	c.TickSize = "0.000000000000000001"
	if err := c.validate(); err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"", "-1", "0", "NaN", "+Inf", "1e999", "0.10", "0x1p-1"} {
		c.TickSize = value
		if c.validate() == nil {
			t.Errorf("accepted invalid tick_size %q", value)
		}
	}
	for _, change := range []func(*Config){
		func(c *Config) { c.MatchingAlgorithm = "unknown" },
		func(c *Config) { c.SelfTradePolicy = "" },
		func(c *Config) { c.QuantityDecimalPlaces = -1 },
		func(c *Config) { c.QuantityDecimalPlaces = 19 },
	} {
		bad := defaultConfig()
		change(&bad)
		if bad.validate() == nil {
			t.Errorf("accepted invalid config %+v", bad)
		}
	}
}
