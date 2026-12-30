package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
)

// encoding/json always escapes two JavaScript line separators. The canonical
// UTF-8 representation leaves them literal. Consume doubled backslashes first
// so that a symbol containing the six literal characters \u2028 stays intact.
var unescapeSeparators = strings.NewReplacer(
	`\\`, `\\`, `\u2028`, "\u2028", `\u2029`, "\u2029",
)

func (s bookState) digest() (string, error) {
	var buf strings.Builder
	encoder := json.NewEncoder(&buf)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(s); err != nil {
		return "", err
	}
	compact := strings.TrimSuffix(buf.String(), "\n")
	h := sha256.New()
	if _, err := unescapeSeparators.WriteString(h, compact); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
