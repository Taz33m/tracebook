package main

import "testing"

const hello = `{"type":"hello","protocol":"tracebook.conformance","protocol_version":1}`

func TestSupportHello(t *testing.T) {
	if c, err := parseHello([]byte(hello)); err != nil || c != defaultConfig() {
		t.Fatal(c, err)
	}
	for _, bad := range []string{
		`{"type":"hello","protocol":"other","protocol_version":1}`,
		`{"type":"hello","protocol":"tracebook.conformance","protocol_version":true}`,
		`{"type":"hello","protocol":"tracebook.conformance","protocol_version":1.0}`,
		`{"type":"hello","protocol":"tracebook.conformance","protocol_version":2}`,
		`{"type":"hello","protocol":"tracebook.conformance","protocol_version":1,"config":null}`,
	} {
		if _, err := parseHello([]byte(bad)); err == nil {
			t.Errorf("accepted invalid hello %s", bad)
		}
	}
}

func TestSupportCounters(t *testing.T) {
	for _, bad := range []string{
		`{"type":"event","index":0,"event":{"op":"clear","symbol":"X"}}`,
		`{"type":"event","index":2,"event":{"op":"clear","symbol":"X"}}`,
		`{"type":"event","index":1.0,"event":{"op":"clear","symbol":"X"}}`,
		`{"type":"event","index":1,"event":null}`,
		`{"type":"snapshot","index":0.0}`, `{"type":"snapshot","index":1}`,
		`{"type":"snapshot"}`, `{"type":"finish"}`, `{"type":"finish","event_count":-1}`,
		`{"type":"finish","event_count":1}`, `{"type":"finish","event_count":false}`,
		`{"type":"finish","event_count":0,"event_count":0}`, hello,
	} {
		if _, err := parseRequest([]byte(bad), 0); err == nil {
			t.Errorf("accepted invalid frame %s", bad)
		}
	}
}
