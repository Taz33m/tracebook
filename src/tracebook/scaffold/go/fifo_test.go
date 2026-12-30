package main

import (
	"errors"
	"testing"
)

type probeBook struct {
	reads, commands, closes int
	err                     error
	live                    []QueueOrder
}

func (p *probeBook) Read(q *Queue) error {
	p.reads++
	for _, o := range p.live {
		if err := q.Add(o); err != nil {
			return err
		}
	}
	return p.err
}

func (p *probeBook) Execute(Command) (Result, error) {
	p.commands++
	return Applied(), nil // intentionally no mutation
}

func (p *probeBook) Close() error {
	p.closes++
	return p.err
}

func TestSupportBindFIFOObservesNativeStateAndDoesNotPredictSuccess(t *testing.T) {
	id := Identity{Name: "probe", Version: "1", Language: "Go"}
	p := &probeBook{}
	h := BindFIFO(defaultConfig(), id, 0, func(string) (FIFOMarket, error) { return p, nil })
	if err := h.open(); err != nil {
		t.Fatal(err)
	}
	e := Event{Op: "new", Symbol: "X", OrderID: 1, Side: "BUY", Price: "1", Quantity: "2"}
	for i := 0; i < 3; i++ {
		if r, err := h.apply(e); err != nil || r.Outcome.Status != "applied" {
			t.Fatalf("unexpected result %+v %v", r, err)
		}
		if s, err := h.state(); err != nil || s.count != 0 {
			t.Fatalf("predicted order despite missing native mutation: %+v %v", s, err)
		}
	}
	if p.reads != 4 || p.commands != 3 {
		t.Fatalf("want one initial read plus one per event, got %+v", p)
	}
	p.live = []QueueOrder{{1, 2, 3, "BUY", 100, 7}}
	if s, err := h.state(); err != nil || s.Books[0].Bids[0] != Limit(1, 3, "1", "7") {
		t.Fatalf("stale native observation %+v %v", s, err)
	}
	if r, err := h.apply(e); err != nil || *r.Outcome.Reason != DuplicateID || p.commands != 3 {
		t.Fatal("duplicate entered the engine")
	}
	p.err = errors.New("lost native queue")
	if _, err := h.state(); !errors.Is(err, p.err) {
		t.Fatal("hidden native read fault")
	}
	if _, err := h.apply(e); !errors.Is(err, p.err) {
		t.Fatal("partial ID index reused after failed observation")
	}
}

func TestSupportBindFIFOScopesClearCloseAndMissingIDsToOneMarket(t *testing.T) {
	var books []*probeBook
	h := BindFIFO(defaultConfig(), Identity{Name: "probe", Version: "1", Language: "Go"}, 0,
		func(string) (FIFOMarket, error) {
			p := &probeBook{}
			books = append(books, p)
			return p, nil
		})
	if err := h.open(); err != nil {
		t.Fatal(err)
	}
	if r, err := h.apply(Event{Op: "cancel", Symbol: "X", OrderID: 9}); err != nil || *r.Outcome.Reason != NotActive || len(books) != 0 {
		t.Fatal("unknown cancel created a book")
	}
	for _, symbol := range []string{"X", "Y", "X"} {
		if _, err := h.apply(Event{Op: "clear", Symbol: symbol}); err != nil {
			t.Fatal(err)
		}
	}
	if books[0].closes != 1 || books[1].closes != 0 || books[2].closes != 0 {
		t.Fatal("wrong book closed")
	}
	if s, err := h.state(); err != nil || len(s.Books) != 2 || s.count != 0 {
		t.Fatal("missing empty market")
	}
	books[1].err = errors.New("failed shutdown")
	if err := h.Close(); !errors.Is(err, books[1].err) || books[1].closes != 1 || books[2].closes != 1 {
		t.Fatal("failed close must surface and still release both markets")
	}
}

type callbackBook struct{ probeBook }

func (b *callbackBook) Read(q *Queue) error {
	for _, row := range b.live {
		_ = q.Add(row) // model a walk with a void native callback
	}
	return nil
}

func TestSupportBindFIFORejectsPartialQueuesEvenWhenReaderCannotReturnAnError(t *testing.T) {
	g, _ := defaultConfig().Grid(0)
	b := &callbackBook{}
	m := &market{FIFOMarket: b}
	b.live = []QueueOrder{
		{1, 11, 0, "BUY", 100, 7},
		{2, 11, 0, "BUY", 100, 2}, // same native ID
		{3, 13, 0, "BUY", 100, 5},
	}
	if _, err := m.observe("X", g); err == nil || m.observed {
		t.Fatal("partial queue was accepted")
	}
	b.live[1].NativeID = 12
	if state, err := m.observe("X", g); err != nil || len(state.Bids) != 3 || !m.observed {
		t.Fatalf("fresh observation did not recover: %+v %v", state, err)
	}
}

func TestSupportBindFIFORejectsUnreportableRemainderBeforeExecute(t *testing.T) {
	cfg := defaultConfig()
	cfg.QuantityDecimalPlaces = 1
	p := &probeBook{live: []QueueOrder{{1, 10, 4, "BUY", 100, 1234}}}
	h := BindFIFO(cfg, Identity{Name: "probe", Version: "1", Language: "Go"}, 3,
		func(string) (FIFOMarket, error) { return p, nil })
	if err := h.open(); err != nil {
		t.Fatal(err)
	}
	if _, err := h.apply(Event{Op: "clear", Symbol: "X"}); err != nil {
		t.Fatal(err)
	}
	e := Event{Op: "reduce", Symbol: "X", OrderID: 1, Quantity: "1.184"}
	if _, err := h.apply(e); err != ErrOutputPrecision || p.commands != 0 {
		t.Fatalf("reduction leaving 0.05 reached Execute or hid the error: %v, calls %d", err, p.commands)
	}
	e.Quantity = "1.183" // 0.051 rounds up to a visible 0.1
	if _, err := h.apply(e); err != nil || p.commands != 1 {
		t.Fatalf("blocked reportable reduction: %v, calls %d", err, p.commands)
	}
	e.Quantity = "1.234" // full removal needs no resting row
	if _, err := h.apply(e); err != nil || p.commands != 2 {
		t.Fatalf("blocked full removal: %v, calls %d", err, p.commands)
	}
}

func TestSupportBindFIFODustIsIndependentOfReportPrecision(t *testing.T) {
	for _, output := range []int{0, 12, 18} {
		cfg := defaultConfig()
		cfg.QuantityDecimalPlaces = output
		p := &probeBook{live: []QueueOrder{{1, 10, 4, "BUY", 100, 1_000_000_000_000_000_000}}}
		h := BindFIFO(cfg, Identity{Name: "probe", Version: "1", Language: "Go"}, 18,
			func(string) (FIFOMarket, error) { return p, nil })
		if err := h.open(); err != nil {
			t.Fatal(err)
		}
		newOrder := Event{Op: "new", Symbol: "X", OrderID: 2, Side: "BUY", Price: "1", Quantity: "9.99999e-13"}
		replace := Event{Op: "replace", Symbol: "X", OrderID: 1, Quantity: newOrder.Quantity}
		for _, tc := range []struct {
			event Event
			code  string
		}{{newOrder, InvalidOrder}, {replace, InvalidReplacement}} {
			r, err := h.apply(tc.event)
			if err != nil || r.Outcome.Reason == nil || *r.Outcome.Reason != tc.code || p.commands != 0 {
				t.Fatalf("output %d, %s below FIFO minimum: %+v, %v, calls %d", output, tc.event.Op, r, err, p.commands)
			}
		}
		newOrder.Quantity, replace.Quantity = "1e-12", "1e-12"
		for i, e := range []Event{newOrder, replace} {
			_, err := h.apply(e)
			if output == 0 {
				if err != ErrOutputPrecision || p.commands != 0 {
					t.Fatal("valid minimum must produce an output precision error on a coarse grid")
				}
			} else if err != nil || p.commands != i+1 {
				t.Fatalf("valid minimum blocked for %s at output %d: %v", e.Op, output, err)
			}
		}
	}
}
