# The active interpreter selects the CI matrix entry. Activate a dev environment first.
set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Run the same source checks, coverage threshold and behavioral smokes as Actions.
ci: check coverage smoke

# Fast feedback without starting the test suite.
check: format-check lint types static compile

format-check:
    python -m black --check src tests examples integrations experiments tools

lint:
    python -m flake8 src tests examples integrations experiments tools

types:
    python -m mypy --python-version "$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" src/tracebook experiments tools

static:
    python -m bandit -q -r src integrations tools

compile:
    python -m compileall -q src tests examples integrations experiments tools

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
wheel-smoke:
    bash tools/smoke_wheel_pair.sh
