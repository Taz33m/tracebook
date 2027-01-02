# The active interpreter selects the CI matrix entry. Activate a dev environment first.
set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Run the same source checks, coverage threshold and behavioral smokes as Actions.
ci: check coverage smoke

# Fast feedback without starting the test suite.
check: format-check lint types static compile

format-check:
    python -m black --check src tests examples integrations tools

lint:
    python -m flake8 src tests examples integrations tools

types:
    python -m mypy --python-version "$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" src/tracebook tools

static:
    python -m bandit -q -r src integrations tools

compile:
    python -m compileall -q src tests examples integrations tools

# Run a subset, for example just test tests/test_paired_minimize.py
[positional-arguments]
test *args:
    python -m pytest "$@"

coverage:
    python -m pytest --cov=tracebook --cov-report=term-missing --cov-fail-under=75

smoke:
    tracebook-sim --duration 1 --throughput 50 --algorithm FIFO --seed 1337 --warmup-seconds 0.01
    tracebook-benchmark --scenario smoke --duration 1 --throughput 50 --seed 1337 --warmup-seconds 0.01 --output benchmark_results/ci-smoke.json

# Check built wheels in a clean disposable environment, preserving editable installs.
[positional-arguments]
wheel-smoke output="dist":
    bash tools/smoke_wheel_pair.sh "$1"

# Build and inspect a fresh pair. Never glob stale artifacts from a previous run.
[positional-arguments]
packages output="dist":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -- "$1"
    python -m build --sdist --wheel --outdir "$1/conformance" .
    python -m build --sdist --wheel --outdir "$1/simulator" packaging/tracebook-sim
    python -m twine check "$1/conformance/"* "$1/simulator/"*
    python tools/verify_distribution_privacy.py "$1/conformance/"* "$1/simulator/"*

# Repeat the local package and installation gates in a fresh workspace.
check-packages:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    just packages "$tmp/dist"
    just wheel-smoke "$tmp/dist"

# Rebuild eight pinned adapters, the 60 historical cases and 1,920 revision comparisons.
regressions:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    integrations/regression_pairs/build.sh "$tmp/engines"
    just regressions-check "$tmp/engines"

# Reuse a local build and verify the complete archived report.
[positional-arguments]
regressions-check engines:
    #!/usr/bin/env bash
    set -euo pipefail
    d=integrations/regression_pairs
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    python "$d/benchmark.py" "$1" --traces "$tmp/cases/inputs" > "$tmp/results.csv"
    diff -u "$d/results.csv" "$tmp/results.csv"
    cmp "$d/masked.jsonl" "$tmp/cases/inputs/fok-masked-CANCEL_RESTING-buy-1.jsonl"
    candidate=$(python -c 'import shlex,sys;print(shlex.quote(sys.argv[1]))' "$1/111def110fde5eee5c756463f7546e3e22fb4f8f")
    control=$(python -c 'import shlex,sys;print(shlex.quote(sys.argv[1]))' "$1/25a2ce7fbcd44bebeae6a503b23221b018422438")
    just investigate "$d/masked.jsonl" "$candidate" "$control" "$tmp/review" --self-trade-policy CANCEL_RESTING
    cmp "$d/reduced.jsonl" "$tmp/review/reduced.jsonl"
    diff -u "$d/proof.json" "$tmp/review/proof.json"
    python "$d/transitions.py" "$1" > "$tmp/transitions.json"
    diff -u "$d/transitions.json" "$tmp/transitions.json"
    python "$d/export_coverage.py" "$1" > "$tmp/export-coverage.json"
    diff -u "$d/export-coverage.json" "$tmp/export-coverage.json"
    just changed-example "$1" "$tmp/changed"
    python "$d/agent_proposals.py" "$1"
    echo "60 historical cases (36 reduced), 1,920 revision comparisons and both reproducers agree."

# Run pure replay invariants, then exercise the real page in a browser.
viewer: viewer-model
    node --test tests/test_viewer_browser.cjs tests/test_agent_page.cjs

viewer-model:
    node --input-type=module --check < viewer/app.js
    node --check viewer/checkpoints.mjs
    node --test tests/test_viewer_model.cjs

# Recheck a candidate against a control and generate local JSON and Markdown replays.
[positional-arguments]
investigate trace candidate control destination *options:
    #!/usr/bin/env bash
    set -euo pipefail
    trace=$1 candidate=$2 control=$3 destination=$4
    shift 4
    tracebook-conformance investigate "$trace" --candidate-cmd "$candidate" --control-cmd "$control" --output-dir "$destination" "$@"

# Reproduce and verify an actual change in symptoms on two pinned Go builds.
[positional-arguments]
changed-example engines destination:
    #!/usr/bin/env bash
    set -euo pipefail
    d=integrations/regression_pairs
    read -r family repo before after < "$d/revisions.txt"
    baseline=$(python -c 'import shlex,sys;print(shlex.quote(sys.argv[1]))' "$1/$before")
    candidate=$(python -c 'import shlex,sys;print(shlex.quote(sys.argv[1]))' "$1/$after")
    for option in --output-dir --verify; do
        code=0
        tracebook-conformance compare "$d/changed-go.jsonl" --algorithm pro_rata \
            --self-trade-policy CANCEL_RESTING --baseline-cmd "$baseline" --candidate-cmd "$candidate" \
            --baseline-version "$before" --candidate-version "$after" --repeat 2 --reduce-trials 50 \
            "$option" "$2" > /dev/null || code=$?
        if [[ $code != 1 ]]; then
            echo "Expected the Go change to exit 1, got $code" >&2
            exit 1
        fi
    done
    python "$d/check_changed.py" "$2"

# Compare local builds. Exit 1 flags a changed result, exit 2 means the run is incomplete.
[positional-arguments]
compare baseline candidate *args:
    #!/usr/bin/env bash
    set -euo pipefail
    baseline=$1 candidate=$2
    shift 2
    tracebook-conformance compare --baseline-cmd "$baseline" --candidate-cmd "$candidate" "$@"

# Build the optional C++ bridge and independently reproduce the pinned queue change.
[positional-arguments]
cpp-check checkout:
    #!/usr/bin/env bash
    set -euo pipefail
    test -d "$1/src/book"
    export TRACEBOOK_TEST_SCAFFOLD_CPP=1
    export TRACEBOOK_LIQUIBOOK_CHECKOUT="$(cd "$1" && pwd)"
    python -m pytest tests/test_scaffold_cpp*.py

# Check actual upstream order callbacks, executions and deliberate translation errors.
[positional-arguments]
recording-check checkout:
    python -m integrations.recording_trials "$1" --mode live

# Compare a fresh binding with the original Go adapter on identical engine sources.
geseq-check:
    #!/usr/bin/env bash
    set -euo pipefail
    export GOWORK=off
    (cd integrations/scaffold_go/geseq && go mod download && go mod verify)
    go mod download -json github.com/Taz33m/orderbook@v0.0.0-20260719230743-c548804a7b38 >/dev/null
    export TRACEBOOK_TEST_GESEQ=1 TRACEBOOK_TEST_GESEQ_DRAFT=1
    python -m pytest tests/test_scaffold_go_adoption*.py

# Compile the Java starter and prove two fresh builds using the same three source pins.
[positional-arguments]
java-check checkout:
    #!/usr/bin/env bash
    set -euo pipefail
    for dependency in coralme coralds coralpool; do test -d "$1/$dependency/src/main/java"; done
    export TRACEBOOK_TEST_SCAFFOLD_JAVA=1 TRACEBOOK_TEST_SCAFFOLD_JAVA_CAPTURE=1
    export TRACEBOOK_CORAL_ROOT="$(cd "$1" && pwd)"
    python -m pytest tests/test_scaffold_java*.py

# Check the dependency-free Node starter, then its pinned TypeScript engine.
node-check:
    #!/usr/bin/env bash
    set -euo pipefail
    trial="$(mktemp -d)"
    trap 'rm -rf "$trial"' EXIT
    cp integrations/scaffold_node/{package.json,package-lock.json} "$trial"
    (cd "$trial" && npm ci --ignore-scripts --no-audit --no-fund)
    export TRACEBOOK_TEST_SCAFFOLD_NODE=1 TRACEBOOK_NODE_TRIAL_MODULES="$trial/node_modules"
    python -m pytest tests/test_scaffold_node*.py

# Replay identical FIFO workloads and verify a separate native iceberg regression.
go-comparison:
    #!/usr/bin/env bash
    set -euo pipefail
    export GOWORK=off GOTOOLCHAIN=local
    for dir in integrations/intrepid_orderbook integrations/scaffold_go/{geseq,crypton}; do
        (cd "$dir" && go mod download)
    done
    python -m integrations.scaffold_go.compare --check
    sh integrations/scaffold_go/iceberg/verify.sh

# Regenerate the two independent maker lifecycles without an adapter.
geseq-state:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    (cd integrations/scaffold_go/geseq && GOWORK=off go run -mod=readonly ./state) > "$tmp/live"
    cmp src/tracebook/recording/samples/geseq.jsonl "$tmp/live"
    tracebook check-state "$tmp/live"

node-state:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    cp integrations/scaffold_node/{package.json,package-lock.json,pin.mjs,state.mjs} "$tmp"
    (cd "$tmp" && npm ci --ignore-scripts --no-audit --no-fund && node state.mjs > live)
    cmp src/tracebook/recording/samples/node.jsonl "$tmp/live"
    tracebook check-state "$tmp/live"

# Go 1.24+ and Node 24. Compare native captures before running the checker.
native-state: geseq-state node-state
    sh integrations/scaffold_go/iceberg/verify.sh
