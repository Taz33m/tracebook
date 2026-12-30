package main

import "testing"

func TestSupportNormalizedEvents(t *testing.T) {
	e, err := parseEvent([]byte(`{"op":"new","symbol":"BTC","side":"BUY","order_id":9007199254740993,"quantity":1.00e-6,"price":1.015,"timestamp_ns":18446744073709551615}`))
	if err != nil || e.OrderID != 9007199254740993 || e.Quantity != "1.00e-6" ||
		e.Price != "1.015" || e.Owner != -1 || e.OrderType != "LIMIT" ||
		e.TimestampNS == nil || *e.TimestampNS != 1<<64-1 {
		t.Fatal(e, err)
	}
	replacement, err := parseEvent([]byte(`{"op":"replace","symbol":"X","order_id":1,"price":null,"quantity":0,"side":null,"timestamp_ns":null}`))
	if err != nil || replacement.Quantity != "0" || replacement.Price != "" {
		t.Fatal(replacement, err)
	}
	// Leave nonpositive submissions to the engine's business validation.
	for _, valid := range []string{
		`{"op":"new","symbol":"X","order_id":1,"side":"BUY","order_type":"MARKET","quantity":3}`,
		`{"op":"new","symbol":"X","order_id":1,"side":"SELL","quantity":-1,"price":0}`,
		`{"op":"clear","symbol":"X","order_id":null}`,
	} {
		if _, err := parseEvent([]byte(valid)); err != nil {
			t.Errorf("rejected %s: %v", valid, err)
		}
	}
}

func TestSupportMalformedEvents(t *testing.T) {
	for _, bad := range []string{
		`{"op":"cancel","symbol":"X","order_id":18446744073709551616}`,
		`{"op":"new","symbol":"X","order_id":1,"side":"BUY","quantity":1}`,
		`{"op":"new","symbol":"X","order_id":1,"side":"BID","quantity":1,"price":1}`,
		`{"op":"cancel","symbol":"X","order_id":1.0}`,
		`{"op":"cancel","symbol":"X","order_id":1,"order_id":2}`,
		`{"op":"reduce","symbol":"X","order_id":1,"quantity":0}`,
		`{"op":"replace","symbol":"X","order_id":1,"quantity":"1"}`,
		`{"op":"replace","symbol":"X","order_id":1,"price":1e999}`,
		`{"op":"replace","symbol":"X","order_id":1}`,
		`{"op":"clear","symbol":" "}`, `{"op":"clear","symbol":"X","owner":null}`,
		`{"op":"skip","symbol":"X","order_id":1}`,
	} {
		if _, err := parseEvent([]byte(bad)); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
}

func TestSupportSymbolEscapes(t *testing.T) {
	for _, bad := range []string{`\ud800`, `\uDe00`, `\ud800\u0061`, `\udc00\ud800`} {
		raw := `{"op":"clear","symbol":"` + bad + `"}`
		if _, err := parseEvent([]byte(raw)); err == nil {
			t.Errorf("accepted ambiguous symbol %s", raw)
		}
	}
	raw := `{"op":"clear","symbol":"\ufffd\\ud800\ud83d\ude00"}`
	if e, err := parseEvent([]byte(raw)); err != nil || e.Symbol != "\ufffd\\ud800😀" {
		t.Fatal(e, err)
	}
}
