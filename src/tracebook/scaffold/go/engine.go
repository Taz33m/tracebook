package main

// Start here. Keep the native engine and any source-ID mappings local to
// this session. Attach methods or closures to the callbacks below.
// e.g. n := &nativeAdapter{config: config} and Submit: n.submit.
// For a serial, per-symbol integer FIFO engine, see BindFIFO in fifo.go.
// It needs a market constructor plus Execute(Command) and Read(*Queue).
func bind(config Config) Hooks {
	return Hooks{
		Identity: Identity{Name: "", Version: "", Language: "Go"},

		// func() error. Apply config, fail unsupported profiles explicitly.
		Open: nil,

		// Each callback takes Event and returns (Result, error).
		// Use Applied(fills...) or Rejected(code, detail) for native decisions.
		// Return Result{}, err for unsupported capabilities or adapter faults.
		Submit:  nil, // submit LIMIT, MARKET, IOC or FOK, report fills in execution order
		Cancel:  nil, // locate by symbol + source ID
		Reduce:  nil, // subtract Quantity from the remaining size, preserve priority
		Replace: nil, // empty Price or Quantity means unchanged, retain source ID
		Clear:   nil, // reset only the requested symbol, keep the empty book visible

		// func() ([]Book, error). Read native queues after every event.
		Snapshot: nil,

		// Optional func() error. Release resources before confirming finish.
		Close: nil,
	}
}
