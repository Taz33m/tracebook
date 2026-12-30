package main

import "testing"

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
