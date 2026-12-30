package main

import (
	"slices"
	"testing"
)

// These checks identify every missing translation in one pass. Run an
// individual check during development with go test -run TestEngineHooks/Reduce.
func TestEngineHooks(t *testing.T) {
	h := bind(defaultConfig())
	t.Run("Identity", func(t *testing.T) {
		if err := h.Identity.validate(); err != nil {
			t.Fatal(err)
		}
	})
	for _, check := range []struct {
		name    string
		missing bool
		task    string
	}{
		{"Open", h.Open == nil, "configure a fresh native engine"},
		{"Submit", h.Submit == nil, "submit orders and return fills in execution order"},
		{"Cancel", h.Cancel == nil, "cancel an active source order"},
		{"Reduce", h.Reduce == nil, "remove a quantity without losing priority"},
		{"Replace", h.Replace == nil, "amend remaining quantity or price under the same source ID"},
		{"Clear", h.Clear == nil, "reset one symbol"},
		{"Snapshot", h.Snapshot == nil, "read native resting queues including empty books"},
	} {
		t.Run(check.name, func(t *testing.T) {
			if check.missing {
				t.Errorf("engine.go: implement %s to %s", check.name, check.task)
			}
		})
	}
}

// A callback that merely returns Applied() still has to produce these native
// fills and queues. This is one FIFO smoke scenario, not a qualification run.
func TestEngineLifecycle(t *testing.T) {
	h := bind(defaultConfig())
	if err := h.open(); err != nil {
		t.Fatal(err)
	}
	if h.Close != nil {
		t.Cleanup(func() {
			if err := h.Close(); err != nil {
				t.Errorf("Close: %v", err)
			}
		})
	}

	first := Limit(10, 7, "100", "3")
	second := Limit(20, 8, "100", "2")
	reduced := Limit(10, 7, "100", "2")
	replaced := Limit(10, 7, "100", "1")
	buy := `{"op":"new","symbol":"X","side":"BUY","order_id":10,"price":100,"quantity":3,"owner":7}`
	for i, step := range []struct {
		event  string
		reason string
		fills  []Fill
		bids   []Resting
	}{
		{buy, "", nil, []Resting{first}},
		{buy, DuplicateID, nil, []Resting{first}},
		{`{"op":"new","symbol":"X","side":"BUY","order_id":20,"price":100,"quantity":2,"owner":8}`,
			"", nil, []Resting{first, second}},
		{`{"op":"reduce","symbol":"X","order_id":10,"quantity":1}`,
			"", nil, []Resting{reduced, second}},
		{`{"op":"replace","symbol":"X","order_id":10,"quantity":1}`,
			"", nil, []Resting{second, replaced}},
		{`{"op":"new","symbol":"X","side":"SELL","order_id":30,"price":100,"quantity":2}`,
			"", []Fill{{"X", 20, 30, "100", "2"}}, []Resting{replaced}},
		{`{"op":"cancel","symbol":"X","order_id":10}`, "", nil, nil},
		{`{"op":"cancel","symbol":"X","order_id":10}`, NotActive, nil, nil},
		{buy, "", nil, []Resting{first}},
		{`{"op":"clear","symbol":"X"}`, "", nil, nil},
	} {
		e, err := parseEvent([]byte(step.event))
		if err != nil {
			t.Fatal(err)
		}
		result, err := h.apply(e)
		if err != nil {
			t.Fatalf("event %d %s: %v", i+1, step.event, err)
		}
		var reason string
		if result.Outcome.Reason != nil {
			reason = *result.Outcome.Reason
		}
		if reason != step.reason || !slices.Equal(result.Trades, step.fills) {
			t.Fatalf("event %d %s: reason %q, fills %+v, want %q and %+v",
				i+1, step.event, reason, result.Trades, step.reason, step.fills)
		}
		state, err := h.state()
		if err != nil {
			t.Fatalf("event %d snapshot: %v", i+1, err)
		}
		if len(state.Books) != 1 || state.Books[0].Symbol != "X" || len(state.Books[0].Asks) != 0 ||
			!slices.Equal(state.Books[0].Bids, step.bids) {
			t.Fatalf("event %d %s: snapshot %+v, want X with bids %+v and no asks",
				i+1, step.event, state.Books, step.bids)
		}
	}
}
