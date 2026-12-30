package main

import (
	"strings"
	"testing"
)

func TestSupportNativeDecisions(t *testing.T) {
	fill := Fill{"X", 1, 2, "3.5", "0.1"}
	for _, result := range []Result{Applied(), Applied(fill), Rejected(NotActive, "unknown")} {
		if err := result.validate(); err != nil {
			t.Fatal(err)
		}
	}
	contradiction := Rejected(InvalidOrder, "no")
	contradiction.Trades = []Fill{fill}
	for _, bad := range []Result{
		contradiction,
		{}, Rejected("not active", ""), Applied(Fill{"X", 0, 2, "3", "1"}),
		Applied(Fill{"X", 1, 2, "3.0", "1"}),
	} {
		if err := bad.validate(); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	for _, invalid := range []string{
		"0", "-1", "+1", "01", ".1", "1.", "1.0", "1e-2", "NaN", strings.Repeat("1", 401),
	} {
		fill.Quantity = invalid
		if err := Applied(fill).validate(); err == nil || !strings.Contains(err.Error(), "fill 0: quantity") {
			t.Errorf("quantity %q: %v", invalid, err)
		}
	}
}
