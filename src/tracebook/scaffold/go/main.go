package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(serve(os.Stdin, os.Stdout, bind))
}

const maxFrame = 16 << 20

type protocolError struct{ error }

func serve(in io.Reader, out io.Writer, factory func(Config) Hooks) int {
	err := session(in, out, factory)
	if err == nil {
		return 0
	}
	code := "ADAPTER_ERROR"
	var bad protocolError
	if errors.As(err, &bad) {
		code = "PROTOCOL_ERROR"
	}
	_ = reply(out, map[string]any{"type": "error", "code": code, "message": err.Error()})
	return 2
}

// Write one complete line immediately. The host waits for each response
// before sending the next event.
func reply(out io.Writer, payload any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if len(data) > maxFrame {
		return fmt.Errorf("response exceeds %d bytes", maxFrame)
	}
	_, err = out.Write(append(data, '\n'))
	return err
}

func session(in io.Reader, out io.Writer, factory func(Config) Hooks) error {
	lines := bufio.NewScanner(in)
	lines.Buffer(make([]byte, 4096), maxFrame+1)
	if !lines.Scan() {
		return protocolError{errors.New("expected hello")}
	}
	c, err := parseHello(lines.Bytes())
	if err != nil {
		return protocolError{err}
	}
	h := factory(c)
	if err := h.open(); err != nil {
		return fmt.Errorf("open: %w", err)
	}
	defer func() {
		if h.Close != nil {
			_ = h.Close() // best effort after an earlier failure
		}
	}()
	if err := reply(out, map[string]any{
		"type": "ready", "protocol": protocol, "protocol_version": protocolVersion, "engine": h.Identity,
	}); err != nil {
		return err
	}

	var last uint64
	for lines.Scan() {
		if len(bytes.TrimSpace(lines.Bytes())) == 0 {
			continue
		}
		req, err := parseRequest(lines.Bytes(), last)
		if err != nil {
			return protocolError{err}
		}
		switch req.kind {
		case "event":
			last++
			if err := observe(out, h, req.event, last); err != nil {
				return fmt.Errorf("event %d (%s %q): %w", last, req.event.Op, req.event.Symbol, err)
			}
		case "snapshot":
			state, err := h.state()
			if err != nil {
				return fmt.Errorf("snapshot %d: %w", last, err)
			}
			if err := reply(out, map[string]any{"type": "snapshot", "index": last, "state": state}); err != nil {
				return err
			}
		case "finish":
			if closeEngine := h.Close; closeEngine != nil {
				h.Close = nil
				if err := closeEngine(); err != nil {
					return fmt.Errorf("close: %w", err)
				}
			}
			return reply(out, map[string]any{"type": "complete", "event_count": last})
		}
	}
	if err := lines.Err(); err != nil {
		return protocolError{err}
	}
	return protocolError{errors.New("input ended before finish")}
}

func observe(out io.Writer, h Hooks, e Event, index uint64) error {
	result, err := h.apply(e)
	if err != nil {
		return err
	}
	state, err := h.state()
	if err != nil {
		return fmt.Errorf("snapshot: %w", err)
	}
	hash, err := state.digest()
	if err != nil {
		return err
	}
	return reply(out, map[string]any{
		"type": "observation", "index": index, "outcome": result.Outcome, "trades": result.Trades,
		"state_hash": hash, "resting_order_count": state.count,
	})
}
