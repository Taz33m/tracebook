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
    original="$tmp/$mod-original.jsonl"
    control="$tmp/$mod-control.jsonl"
    go test -mod=readonly -modfile="$mod" -count=1 -v . -args -expect-stale -observations="$original"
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
before = "\t\tdelete(e.icebergOrders, ib.Order.ID)\n\t}\n\tdst = e.cascadeStops(dst)"
after = (
    "\t\tdelete(e.icebergOrders, ib.Order.ID)\n"
    "\t} else if status == types.OrderStatusFilled {\n"
    "\t\tstatus = ib.Order.Status\n"
    "\t}\n\tdst = e.cascadeStops(dst)"
)
if text.count(before) != 1:
    raise SystemExit("unexpected ProcessIceberg implementation")
original.write_text(text.replace(before, after))
PY
    go test -mod=readonly -modfile="$tmp/control.mod" -count=1 -v . -args -observations="$control"
    go test -mod=readonly -modfile="$tmp/control.mod" -count=1 "$module/pkg/matching"
    cmp affected.jsonl "$original"
    cmp control.jsonl "$control"
    code=0
    tracebook check-state "$original" --output "$tmp/$mod-report.json" || code=$?
    test "$code" -eq 1
    tracebook check-state "$control"
    python3 - "$tmp/$mod-report.json" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
if report["observations"] != 5 or report["inconsistent_observations"] != 3:
    raise SystemExit("unexpected native case counts")
if [row["session"] for row in report["examples"]] != ["first_peak", "two_peaks", "partial_reload"]:
    raise SystemExit("unexpected failing cases")
if report["violations"] != {"status_disagreement": 3, "terminal_remaining": 3, "terminal_resting": 3}:
    raise SystemExit("unexpected order-state diagnosis")
PY
done
