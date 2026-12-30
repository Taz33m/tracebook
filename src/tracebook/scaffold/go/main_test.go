package main

import (
	"bytes"
	"encoding/json"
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
