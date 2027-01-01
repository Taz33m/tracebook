# Contributing

Thanks for helping make `tracebook` better. This matching-engine conformance,
qualification, and failure-forensics toolkit is early alpha, so the best
contributions are focused, tested, and honest about behavior.

## Development Setup

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -e ".[dev]"
python -m pip install -e "./packaging/tracebook-sim[dashboard]"
```

## Local Checks

With the development environment active, run `just ci`. GitHub Actions runs
the same recipe on Python 3.10 through 3.13. CI uses [Just](https://github.com/casey/just)
1.59.0. Use `just check` for static checks, `just test tests/test_paired_minimize.py`
for a focused run, or `just --list` for all recipes. Package installation and
native integrations run separately.

Run `just viewer-model` with Node 24 for dependency-free replay checks. For
the full browser gate, install Playwright in a temporary directory outside
the repo. The published viewer has no runtime dependencies.

```sh
ui=$(mktemp -d)
npm install --prefix "$ui" --no-package-lock --ignore-scripts playwright@1.59.1
"$ui/node_modules/.bin/playwright" install --with-deps --only-shell chromium
NODE_PATH="$ui/node_modules" just viewer
```

The underlying Python checks are also available individually.

```bash
python -m black --check src tests examples integrations experiments tools
python -m flake8 src tests examples integrations experiments tools
python -m mypy --python-version "$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" src/tracebook experiments tools
python -m bandit -q -r src integrations tools
python -m compileall -q src tests examples integrations experiments tools
python -m pytest --cov=tracebook --cov-report=term-missing --cov-fail-under=75
tracebook-benchmark --scenario smoke --duration 1 --throughput 50 --seed 1337 --warmup-seconds 0.01 --output benchmark_results/local-smoke.json
tracebook-dashboard --demo-simulation --help
tracebook-replay examples/data/sample_events.jsonl --output /tmp/tracebook-replay.json
tracebook-coinbase examples/data/coinbase_btcusd_l3_snapshot.json examples/data/coinbase_btcusd_full.jsonl --tick-size 0.01 --output /tmp/tracebook-coinbase.json
tracebook-corpus verify src/tracebook/corpus/fixtures/coinbase-btcusd-synthetic-v1
tracebook-conformance suite src/tracebook/conformance/fixtures/v2 --candidate python examples/conformance_adapter.py
```

Run `just check-packages` to build, validate and install both distributions
in a temporary directory. For persistent artifacts, run `just packages`
followed by `just wheel-smoke`. The output path defaults to `dist` and must
be new. Both commands accept the same alternate path as their first argument.

For release verification, run the following checks.

```bash
python -m build --sdist --wheel --outdir dist/conformance .
python -m build --sdist --wheel --outdir dist/simulator packaging/tracebook-sim
python tools/verify_distribution_privacy.py dist/conformance/* dist/simulator/*
python -m twine check dist/conformance/* dist/simulator/*
python tools/verify_distribution_split.py \
  --expected-version 0.9.0 \
  --conformance-wheel dist/conformance/*.whl \
  --sim-wheel dist/simulator/*.whl \
  --resolver-runtime-checks
python tools/verify_sdist_wheel_agreement.py \
  --conformance-wheel dist/conformance/*.whl \
  --conformance-sdist dist/conformance/*.tar.gz \
  --sim-wheel dist/simulator/*.whl \
  --sim-sdist dist/simulator/*.tar.gz \
  --expected-version 0.9.0
python tools/smoke_conformance_wheel.py dist/conformance/*.whl
```

Type-check against the active interpreter, as CI does for each supported Python
version. Newer optional dependencies can contain syntax that cannot be parsed
when a newer environment is accidentally checked as Python 3.10. Passing on one
interpreter does not replace the Python 3.10–3.13 CI matrix.

Normalized feed adapters should emit `tracebook.MarketEvent` values and keep
venue-specific parsing, sequence checks, and assumptions outside the core replay
engine. Include a small fixture and strict rejection tests with each adapter.
Fixtures must be synthetic or explicitly redistributable, and adapter semantics
must cite the venue's primary documentation.

Do not commit a live market-data corpus unless the repository has explicit
redistribution permission. Pseudonymized captures are still market data. Corpus
format changes must update schema tests, regenerate the synthetic fixture, and
document an intentional corpus-ID change.

The command reference in `docs/commands.md` is the source of truth for reviewer-facing smoke paths.

Candidate adapters must keep stdout reserved for protocol NDJSON, report source
order IDs rather than private engine IDs, preserve queue order in snapshots, and
include timeout/error tests. Protocol changes require an artifact schema test,
cross-process coverage, a changelog entry, and an explicit versioning decision.
New standard-suite cases must be synthetic, document the semantic edge they
cover, and update the manifest hash intentionally.

The small Python process example wraps Tracebook's own reference adapter and is
only a framing smoke test. A real candidate integration must document its
engine-specific lifecycle, numeric, trade-ID, and snapshot translations,
including measured adapter size and time to first evidence. Do not describe the
workflow's build and command substitutions as the full integration effort.

Maintained third-party integrations belong under `integrations/`. Pin the exact
upstream revision, link its license and primary repository, keep its dependencies
optional, include one native compatibility trace, and run the real upstream code
in a dedicated workflow. Document unsupported semantics as divergences; do not
retrofit them in the adapter merely to produce a green suite.

## Pull Requests

- Keep changes scoped to one clear theme.
- Add or update tests for user-visible behavior.
- Keep performance claims tied to a reproducible benchmark command and machine context.
- Prefer public APIs under `tracebook.*`; do not reintroduce old `src/core` style imports.
- If a change affects matching semantics, include a small example in the PR description.
- If a change fixes a conformance failure, include the minimized trace or add it
  as a regression case.

## Commit Identity

GitHub contributor attribution depends on the commit author email being verified on your GitHub account. Check before committing:

```bash
git config user.name
git config user.email
```

## Reporting Bugs

Please include:

- Python version and OS
- install command used
- minimal code or CLI command that reproduces the issue
- expected vs actual behavior
- relevant benchmark JSON when reporting performance regressions
