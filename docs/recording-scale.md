# Scale of recording inspection and translation

In the original 275,120-command trial, checking a JSONL fixture verified
against native dispatches used **34.1 MiB** of peak resident memory, down from **127.7 MiB**.
The checker reads the fixture alongside the native commands. A mismatch
can now stop the check before a later fixture error. Use JSONL, NDJSON or
CSV for a long expected trace. A JSON array still requires a complete
document in memory. See the [input and publication limits](recording.md#local-data-and-limits).

## Historical results on one machine

The original comparison used CPython 3.12.10 on macOS arm64 and two
local development trees. The [public comparison](#compare-public-source-trees)
below uses the same workloads with later source revisions.
Each cell reports either median
wall time in seconds or the highest process peak RSS in MiB across three
runs. ANA had 27,056 commands, SAN had 275,120 and Nested had 65,536.
The 72 successful runs agreed on output digests and diagnostics within each
workload and command. All 12 separate late-error checks passed.

| Workload | Command | Baseline s | Updated s | Baseline MiB | Updated MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| ANA | `inspect` | 0.269 | 0.222 | 34.2 | 34.1 |
| ANA | `check` | 0.451 | 0.344 | 34.5 | 34.2 |
| ANA | `check --expected` | 0.688 | 0.506 | 43.8 | 34.1 |
| ANA | `translate --expect-trace` | 0.462 | 0.366 | 35.0 | 34.1 |
| SAN | `inspect` | 1.607 | 1.153 | 34.0 | 34.0 |
| SAN | `check` | 3.589 | 2.395 | 34.6 | 34.0 |
| SAN | `check --expected` | 6.214 | 4.074 | 127.7 | 34.1 |
| SAN | `translate --expect-trace` | 4.180 | 2.896 | 34.3 | 34.1 |
| Nested | `inspect` | 0.953 | 0.474 | 34.4 | 34.3 |
| Nested | `check` | 1.172 | 0.728 | 34.3 | 34.1 |
| Nested | `check --expected` | 1.731 | 1.074 | 58.3 | 34.1 |
| Nested | `translate --expect-trace` | 1.199 | 0.760 | 34.3 | 34.1 |

Profiling the original ANA check with an expected fixture showed 81,168
recursive dictionary conversions for 27,056 commands and over 124,000
field path parses. The checker now compares equal normalized events
directly and projects scalar fields for the canonical hash. The mapping
compiles paths once. Nested inspection reuses validated field names within
the 512-path budget. CSV inspection combines per-operation counts for
the overall shape.

## Compare public source trees

Use Bash from the root of a trusted, full Tracebook clone on macOS or
Linux. The harness needs only the Python standard library. The recipe
archives the public baseline and the first revision with the complete
late-error checks. It prints both commit IDs followed by the candidate
tree IDs in the order below. Compare them before interpreting results.
For a comparison against your own committed changes, set
`candidate=$(git rev-parse HEAD)` instead.

| Candidate directory | Git tree ID for the public comparison |
| --- | --- |
| `src/tracebook/recording` | `7e70dc557018403ea67629f47393e5180f8ccc8e` |
| `src/tracebook/events` | `0158304744652dd66b29e2c999100e0cb5d6cb71` |
| `src/tracebook/conformance` | `f66a148e2537713283066df53392d1c1220da717` |
| `integrations/recording_trials` | `76d1559be8b3ecadb39e42c486d84cec858b83f3` |

```bash
set -eo pipefail
baseline=01cf0d807d6aeb532b0dd46146bdfe55a938adb6
candidate=$(git log --reverse --format=%H -S 'def _late_controls(' -- \
  integrations/recording_trials/scale.py | sed -n '1p')
test -n "$candidate"
git rev-parse "$baseline" "$candidate"
for path in src/tracebook/recording src/tracebook/events \
            src/tracebook/conformance integrations/recording_trials; do
  git rev-parse "${candidate}:$path"
done
work=$(mktemp -d)
mkdir "$work/baseline" "$work/candidate"
git archive "$baseline" src | tar -x -C "$work/baseline"
git archive "$candidate" src integrations/__init__.py integrations/recording_trials \
  | tar -x -C "$work/candidate"
cd "$work/candidate"
export PYTHONPATH="$PWD/src"
python -m integrations.recording_trials.scale \
  --baseline "$work/baseline" --case nested --repeats 1
```

In a single run of this recipe on CPython 3.12.10, macOS arm64, the two
versions agreed on all four outputs for 65,536 commands. Both passed
`invalid_expected_tail` and `stale_trace`. The nested trace digest was
`sha256:1e19d759d267aabe5835ae942d20d3dd7ea595ea1b86fdebdd52de2cb9229451`.
Peak RSS for `check --expected` was 58.4 MiB on the baseline and 33.9 MiB
on the candidate.

**Scope of the comparison.** The historical table above predates four
recording fixes present on both sides of this public comparison. They
affect single-column CSV headers, mixed timestamp offsets during inspection,
decimal diagnostics and missing fixtures with redirected stdin. The source
trees also include later scaffold and snapshot changes. The workload
generator, bundled cases and pinned historical input bytes are unchanged.
Only Nested was rerun against the public pair.

For a three-round run including ANA and SAN, stay in the archived candidate
directory and set `upstream` to the absolute path of the
[pinned PythonMatchingEngine checkout](recording-trials.md#run-a-local-check).
The harness reads the two verified CSV files locally. It never imports
upstream code or downloads data.

```bash
python -m integrations.recording_trials.scale \
  --baseline "$work/baseline" --checkout "$upstream" --repeats 3 \
  > "$work/recording-scale.json"
```

The harness uses a temporary directory for every workload and stages the
inputs before timing begins. Keep enough temporary space for the source,
expected fixture, translated output and two copies of the package. For a
shorter run use `--case ana`, `--case san` or `--case nested` and `--repeats 1`.

## What the trial checks

- ANA and SAN are full semicolon-delimited sessions from one engine and
  trading day. The runner translates each session once to create an expected
  fixture. Before timing begins it verifies the fixture's command count and
  ordered trace digest against evidence from the [native gateway](recording-trials.md).
- The nested input repeats 64 commands from the nine bundled v2 cases 1,024
  times with varying timestamps and text IDs above `2**53`. It wraps them in
  JSON objects with integer codes and an escaped field name. The expected
  events are constructed before wrapping. All five operations and four
  order types occur. This is a synthetic ingestion workload. It combines
  separate cases, including intentional rejections, without running a matcher.
- `inspect` uses an explicit operation selector. Both check modes use the
  reviewed mapping. `check --expected` additionally reads canonical JSONL.
  `translate --expect-trace` requires the digest of that fixture. Every run
  uses a fresh file destination. Output SHA-256 and stderr bytes must match across
  both versions and every repetition.
- Once per version and workload, outside timing, the trial appends a malformed
  event to a copy of the expected fixture and separately requests an incorrect
  translation digest. Both errors must return exit status 2 with the expected
  diagnostic and leave no report, trace or staging file.

Each sample starts a fresh `python -I -B -S` process on a source copy without
bytecode caches. It runs the `tracebook-conformance` entry point. Wall time
includes startup, parsing, validation, hashing when applicable, output
publication and process exit. The parent verifies output bytes after timing.
Peak resident set size comes from `getrusage(RUSAGE_SELF)` in each child after
the command returns. The runner records bytes, converting Linux KiB to bytes.
Temporary disk usage and parent-process memory are outside this measurement.
Each command runs baseline then candidate, reversing the order on alternate
rounds. File-system caches stay enabled and host load can vary. There are no
timing thresholds in the tests.
