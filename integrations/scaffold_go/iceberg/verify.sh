#!/bin/sh
# Apply the control to a temporary copy. Never edit the checkout or the module cache.
set -eu
cd "$(dirname "$0")"
export GOWORK=off GOTOOLCHAIN=local
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for mod in go.mod head.mod; do
    go mod download -modfile="$mod"
    go mod verify -modfile="$mod"
    module=github.com/intrepidkarthi/orderbook
    go list -mod=readonly -modfile="$mod" -m "$module"
    src=$(go list -mod=readonly -modfile="$mod" -m -f '{{.Dir}}' "$module")
    go test -mod=readonly -modfile="$mod" -count=1 -v . -args -expect-stale
    copy="$tmp/$mod-src"
    cp -R "$src" "$copy"
    chmod -R u+w "$copy"
    cp "$mod" "$tmp/control.mod"
    cp "${mod%.mod}.sum" "$tmp/control.sum"
    go mod edit -modfile="$tmp/control.mod" -replace="$module=$copy"
    python3 - "$copy/pkg/matching/engine.go" <<'PY'
from pathlib import Path
import sys

original = Path(sys.argv[1])
text = original.read_text()
before = 'dst, _, _ = e.settleRefill(ib.Order, dst)'
after = 'dst, status, reason = e.settleRefill(ib.Order, dst)'
if text.count(before) != 1:
    raise SystemExit("unexpected ProcessIceberg implementation")
original.write_text(text.replace(before, after))
PY
    go test -mod=readonly -modfile="$tmp/control.mod" -count=1 -v .
    go test -mod=readonly -modfile="$tmp/control.mod" -count=1 "$module/pkg/matching"
done
