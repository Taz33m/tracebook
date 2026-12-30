package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

// readFields decodes exactly one flat object. Nested frame payloads are passed
// as RawMessage and checked separately. Plain struct decoding accepts duplicate
// fields, case-insensitive names and null in place of required scalars.
func readFields(data []byte, fields map[string]any, nullable ...string) error {
	if !utf8.Valid(data) {
		return errors.New("frame must be valid UTF-8")
	}
	d := json.NewDecoder(bytes.NewReader(data))
	tok, err := d.Token()
	if err != nil || tok != json.Delim('{') {
		return errors.New("expected a JSON object")
	}
	seen := make(map[string]bool)
	for d.More() {
		key, err := d.Token()
		if err != nil {
			return err
		}
		name := key.(string)
		dest, ok := fields[name]
		if !ok {
			return fmt.Errorf("unknown field %q", name)
		}
		if seen[name] {
			return fmt.Errorf("duplicate field %q", name)
		}
		seen[name] = true
		var raw json.RawMessage
		if err := d.Decode(&raw); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if bytes.Equal(raw, []byte("null")) {
			if !slices.Contains(nullable, name) {
				return fmt.Errorf("%s cannot be null", name)
			}
			continue
		}
		if _, numeric := dest.(*json.Number); numeric && raw[0] == '"' {
			return fmt.Errorf("%s must be a JSON number", name)
		}
		if err := json.Unmarshal(raw, dest); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if s, ok := dest.(*string); ok && strings.ContainsRune(*s, utf8.RuneError) && !validPairs(raw) {
			return fmt.Errorf("%s contains an unpaired UTF-16 surrogate", name)
		}
	}
	if _, err := d.Token(); err != nil {
		return err
	}
	if _, err := d.Token(); err != io.EOF {
		return errors.New("expected a single object per line")
	}
	return nil
}

func parseConfig(raw []byte) (Config, error) {
	c := defaultConfig()
	if raw != nil {
		err := readFields(raw, map[string]any{
			"matching_algorithm": &c.MatchingAlgorithm, "tick_size": &c.TickSize,
			"self_trade_policy": &c.SelfTradePolicy, "quantity_decimal_places": &c.QuantityDecimalPlaces,
		})
		if err != nil {
			return Config{}, err
		}
	}
	return c, c.validate()
}

// encoding/json substitutes U+FFFD for unpaired surrogates, which could merge
// distinct symbols. Inspect only affected strings, after JSON syntax validation.
// An actual replacement character or literal backslash escape is valid.
func validPairs(raw []byte) bool {
	unit := func(escape []byte) rune {
		n, _ := strconv.ParseUint(string(escape[2:6]), 16, 16)
		return rune(n)
	}
	for {
		i := bytes.IndexByte(raw, '\\')
		if i < 0 {
			return true
		}
		raw = raw[i:]
		if raw[1] != 'u' {
			raw = raw[2:]
			continue
		}
		first := unit(raw)
		raw = raw[6:]
		if utf16.IsSurrogate(first) {
			if !bytes.HasPrefix(raw, []byte(`\u`)) || utf16.DecodeRune(first, unit(raw)) == utf8.RuneError {
				return false
			}
			raw = raw[6:]
		}
	}
}
