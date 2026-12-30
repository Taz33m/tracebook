package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

const (
	firstEvent = `{"type":"event","index":1,"event":{"op":"clear","symbol":"X"}}`
	finishOne  = `{"type":"finish","event_count":1}`
)

func testSession(t *testing.T, h Hooks, code int, lines ...string) []map[string]any {
	t.Helper()
	var out bytes.Buffer
	in := strings.NewReader(strings.Join(lines, "\n") + "\n")
	got := serve(in, &out, func(Config) Hooks { return h })
	if got != code || !strings.HasSuffix(out.String(), "\n") {
		t.Fatalf("exit %d, want %d, output %q", got, code, out.String())
	}
	var frames []map[string]any
	for _, line := range strings.Split(strings.TrimSuffix(out.String(), "\n"), "\n") {
		var frame map[string]any
		if err := json.Unmarshal([]byte(line), &frame); err != nil {
			t.Fatal(err)
		}
		frames = append(frames, frame)
	}
	return frames
}

func testHooks() Hooks {
	return Hooks{
		Identity: Identity{Name: "wire-test", Version: "1", Language: "Go"},
		Open:     func() error { return nil },
		Clear:    func(Event) (Result, error) { return Applied(), nil },
		Snapshot: func() ([]Book, error) { return nil, nil },
	}
}

func TestSupportSession(t *testing.T) {
	h := testHooks()
	h.Identity.Revision, h.Identity.SnapshotID = "rev", "src"
	h.Snapshot = func() ([]Book, error) {
		return []Book{{Symbol: "TEST", Bids: []Resting{Limit(10, 7, "100", "2")}}}, nil
	}
	frames := testSession(t, h, 0, hello, firstEvent, `{"type":"snapshot","index":1}`, finishOne)
	if len(frames) != 4 || frames[0]["type"] != "ready" || frames[0]["protocol"] != protocol ||
		frames[0]["engine"].(map[string]any)["snapshot_id"] != "src" ||
		frames[1]["type"] != "observation" || frames[1]["resting_order_count"] != 1.0 ||
		frames[1]["state_hash"] != "18de97d9cb98a7ca4dbc2215a748f7fded7607f05782a33338fcc6f6f0b91c62" ||
		frames[2]["type"] != "snapshot" || frames[2]["index"] != 1.0 ||
		frames[3]["type"] != "complete" || frames[3]["event_count"] != 1.0 {
		t.Fatalf("invalid protocol exchange: %+v", frames)
	}
	if trades, ok := frames[1]["trades"].([]any); !ok || len(trades) != 0 {
		t.Fatal("empty trades must be an array")
	}
}

func TestSupportSessionErrors(t *testing.T) {
	for _, tc := range []struct {
		name, code, detail string
		change             func(*Hooks)
		lines              []string
	}{
		{"invalid hello", "PROTOCOL_ERROR", "expected hello", nil, []string{`{}`}},
		{"missing finish", "PROTOCOL_ERROR", "before finish", nil, []string{hello}},
		{"broken frame", "PROTOCOL_ERROR", "event", nil, []string{hello, `{"type":"event","index":1}`}},
		{"incomplete", "ADAPTER_ERROR", "implement Clear", func(h *Hooks) { h.Clear = nil }, []string{hello, firstEvent}},
		{"snapshot", "ADAPTER_ERROR", "implement Snapshot", func(h *Hooks) { h.Snapshot = nil }, []string{hello, firstEvent}},
		{"zero result", "ADAPTER_ERROR", "Applied", func(h *Hooks) {
			h.Clear = func(Event) (Result, error) { return Result{}, nil }
		}, []string{hello, firstEvent}},
		{"unsupported", "ADAPTER_ERROR", "profile", func(h *Hooks) {
			h.Open = func() error { return errors.New("unsupported profile") }
		}, []string{hello}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := testHooks()
			if tc.change != nil {
				tc.change(&h)
			}
			frames := testSession(t, h, 2, tc.lines...)
			last := frames[len(frames)-1]
			if last["type"] != "error" || last["code"] != tc.code ||
				!strings.Contains(last["message"].(string), tc.detail) {
				t.Fatal(frames)
			}
		})
	}
}

func TestSupportShutdown(t *testing.T) {
	for _, tc := range []struct {
		lines []string
		err   error
		code  int
		last  string
	}{
		{[]string{hello, firstEvent, finishOne}, nil, 0, "complete"},
		{[]string{hello, firstEvent, finishOne}, errors.New("engine still busy"), 2, "error"},
		{[]string{hello, finishOne}, nil, 2, "error"},
		{[]string{hello, firstEvent}, nil, 2, "error"},
	} {
		closes := 0
		h := testHooks()
		h.Close = func() error { closes++; return tc.err }
		frames := testSession(t, h, tc.code, tc.lines...)
		last := frames[len(frames)-1]
		if closes != 1 || last["type"] != tc.last ||
			(tc.err != nil && last["code"] != "ADAPTER_ERROR") {
			t.Fatalf("Close called %d times, frames: %+v", closes, frames)
		}
	}
}
