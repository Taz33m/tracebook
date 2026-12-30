package main

import (
	"encoding/json"
	"errors"
	"fmt"
)

const (
	protocol        = "tracebook.conformance"
	protocolVersion = 1
)

func parseHello(line []byte) (Config, error) {
	var kind, name string
	var version int
	var raw json.RawMessage
	if err := readFields(line, map[string]any{
		"type": &kind, "protocol": &name, "protocol_version": &version, "config": &raw,
	}); err != nil {
		return Config{}, fmt.Errorf("hello: %w", err)
	}
	if kind != "hello" || name != protocol || version != protocolVersion {
		return Config{}, fmt.Errorf("expected hello for %s protocol_version %d", protocol, protocolVersion)
	}
	return parseConfig(raw)
}

type request struct {
	kind  string
	event Event
}

// Check counters and event structure before any mutation in the engine.
func parseRequest(line []byte, last uint64) (request, error) {
	var req request
	var index, count *uint64
	var raw json.RawMessage
	if err := readFields(line, map[string]any{
		"type": &req.kind, "index": &index, "event_count": &count, "event": &raw,
	}); err != nil {
		return request{}, err
	}
	switch req.kind {
	case "event":
		if index == nil || *index == 0 || *index != last+1 || count != nil {
			return request{}, fmt.Errorf("expected contiguous event index %d", last+1)
		}
		e, err := parseEvent(raw)
		if err != nil {
			return request{}, fmt.Errorf("event %d: %w", *index, err)
		}
		req.event = e
	case "snapshot":
		if index == nil || *index != last || count != nil || raw != nil {
			return request{}, fmt.Errorf("expected snapshot index %d", last)
		}
	case "finish":
		if count == nil || *count != last || index != nil || raw != nil {
			return request{}, fmt.Errorf("expected finish event_count %d", last)
		}
	default:
		return request{}, errors.New("expected event, snapshot or finish")
	}
	return req, nil
}
