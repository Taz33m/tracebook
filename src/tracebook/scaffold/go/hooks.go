package main

import (
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"
)

// Identity identifies the engine build. Revision and SnapshotID are optional
// for ordinary comparisons, and must describe the actual source when provided.
type Identity struct {
	Name       string `json:"name"`
	Version    string `json:"version"`
	Language   string `json:"language"`
	Revision   string `json:"revision,omitempty"`
	SnapshotID string `json:"snapshot_id,omitempty"`
}

func (id Identity) validate() error {
	for _, field := range []string{id.Name, id.Version, id.Language} {
		if strings.TrimSpace(field) == "" || !utf8.ValidString(field) {
			return errors.New("engine.go: supply the native engine Name, Version and Language")
		}
	}
	for _, field := range []string{id.Revision, id.SnapshotID} {
		if field != "" && (strings.TrimSpace(field) == "" || !utf8.ValidString(field)) {
			return errors.New("engine.go: invalid Revision or SnapshotID")
		}
	}
	return nil
}

type Handle func(Event) (Result, error)

// Hooks are bound separately for each protocol session. All calls are serial.
// Close is optional for engines with no resources to release.
type Hooks struct {
	Identity                               Identity
	Open                                   func() error
	Submit, Cancel, Reduce, Replace, Clear Handle
	Snapshot                               func() ([]Book, error)
	Close                                  func() error
}

func (h Hooks) open() error {
	if err := h.Identity.validate(); err != nil {
		return err
	}
	if h.Open == nil {
		return errors.New("engine.go: implement Open to configure a fresh native engine")
	}
	return h.Open()
}

func (h Hooks) apply(e Event) (Result, error) {
	var fn Handle
	var name string
	switch e.Op {
	case "new":
		fn, name = h.Submit, "Submit"
	case "cancel":
		fn, name = h.Cancel, "Cancel"
	case "reduce":
		fn, name = h.Reduce, "Reduce"
	case "replace":
		fn, name = h.Replace, "Replace"
	case "clear":
		fn, name = h.Clear, "Clear"
	default:
		return Result{}, fmt.Errorf("unknown op %q", e.Op)
	}
	if fn == nil {
		return Result{}, fmt.Errorf("engine.go: implement %s for %q", name, e.Op)
	}
	result, err := fn(e)
	if err != nil {
		return Result{}, err
	}
	if result.Trades == nil {
		result.Trades = []Fill{}
	}
	return result, result.validate()
}

func (h Hooks) state() (bookState, error) {
	if h.Snapshot == nil {
		return bookState{}, errors.New("engine.go: implement Snapshot to return all native queues")
	}
	books, err := h.Snapshot()
	if err != nil {
		return bookState{}, err
	}
	return newState(books)
}
