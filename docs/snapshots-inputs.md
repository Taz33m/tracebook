# Check which inputs a checkpoint describes

Matching books can hide different commands. For example, changing the
owner of a buyer that fills immediately can leave every resting order
unchanged. Include an input prefix digest in each export to detect this.

## Try two runs

From a checkout with Tracebook installed, compare two algorithms on the
[same four orders](../examples/snapshots/series/pro-rata.jsonl).

```sh
d=examples/snapshots/series
work=$(mktemp -d)
events="$d/pro-rata.jsonl"
tracebook snapshot "$events" --algorithm pro_rata --emit frames --input-digests \
  > "$work/pro-rata.jsonl"
tracebook snapshot "$events" --algorithm fifo --emit frames --input-digests \
  > "$work/fifo.jsonl"
tracebook diff --frames "$work/pro-rata.jsonl" "$work/fifo.jsonl" --input-trace "$events"
```

This returns **1**. The third book differs and the fourth matches.
The input check succeeds for both exports.

```text
Input digests  Rehashed 4 of 4 supplied events. Engine delivery unverified.
Input prefix at event 4  sha256:0c554afaf9f37930a3e57338e386fb79151b22fa11763ebcec8a25827587391e
```

Now change just the last buyer's owner from 4 to 104 and compare two FIFO
runs. Every book still matches. The original trace identifies the changed
export at checkpoint 4.

```sh
python integrations/snapshot_exports/series/inputs.py 1 --last-owner 104 > "$work/changed.jsonl"
tracebook snapshot "$work/changed.jsonl" --algorithm fifo --emit frames --input-digests \
  > "$work/changed-fifo.jsonl"
tracebook diff --frames "$work/fifo.jsonl" "$work/changed-fifo.jsonl" --input-trace "$events"
```

This returns **2** with `actual input_sha256 mismatch against --input-trace`.
No book comparison report is produced. With sparse checkpoints, inspect
the commands since the preceding matching prefix. The checkpoint identifies
where the difference was observed.

## Choose what to check

| Options on `diff --frames` | Evidence required |
| --- | --- |
| Neither option | Existing exports without input digests. Checks aligned book states only. |
| `--input-digests` | Both exporters must declare the same `input_sha256` at every sampled index. Matching declarations can both be wrong. |
| `--input-trace EVENTS` | Recompute every sampled prefix from a separate normalized replay file and check both declarations. This implies `--input-digests`. |

The file must be separate from both exports. Use a trusted copy of the
intended commands. JSONL, NDJSON and CSV are read incrementally. A JSON
document loads in memory. One frame export may still come from stdin.
A check cannot prove the origin of a file, that an engine actually received
the declared commands or that an exporter recorded its own inputs honestly.

By default the trace must end at the last checkpoint. This detects a pair
of exports truncated at the same event. For an intentional partial replay,
specify the independently known boundary, for example `--expect-last 100`
for snapshots generated with `--at 100`. Both exports must reach exactly
that index. The full trace is parsed and only the first 100 commands are
hashed. A shorter trace, malformed suffix, missing declaration, mismatched
prefix or misaligned index invalidates the comparison with exit **2**.
The [book comparison](snapshots-series.md) still returns **0** for matches
and **1** for observed differences. Always check the snapshot producer's
exit status, since it can emit a prefix before finding a bad input row.

## Export from another engine

Append a top-level `input_sha256` to every [series frame](snapshots-series.md#supply-your-own-frames).
This extension applies only to series files. Keep the single-frame protocol
and the contents of `book` or `state` unchanged.

```jsonl
{"index":0,"book":[],"input_sha256":"sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}
```

Hash the normalized commands at dispatch in input order. The digest at
index N covers events 1 through N, including rejected commands and events
between samples. Index 0 uses the empty byte string. Use `sha256:` followed
by 64 lowercase hexadecimal digits. A digest cannot stay unchanged across
adjacent advancing checkpoints.

Use the [canonical JSONL encoder](../src/tracebook/conformance/model.py)
or match its bytes exactly. Every normalized field is present, including
defaults and null values. Keys are sorted and separators have no spaces.
Encode as UTF-8 without a BOM, with a single LF after each object. Continue
one SHA-256 state across the entire prefix. Never append a previous digest
to the input. The first event of the four-order example has these bytes
plus its terminating LF.

```json
{"op":"new","order_id":11,"order_type":"LIMIT","owner":1,"price":100.0,"quantity":1.0,"side":"SELL","symbol":"TEST","timestamp_ns":null}
```

Its digest is `sha256:f77e586461df547cbf08c06c77747ddebe5a103dfd794a602441da4f49a1dddc`.
Formatting and unmapped fields in the source file can change without
changing the digest. For a complete replay the last digest equals
`trace_sha256` from [record check](recording.md) on the same commands.
See the [Go comparison](../integrations/snapshot_exports/README.md#check-input-prefixes)
for a native implementation restricted to this workload's integral units.

## Interpret the JSON report

The optional `input_digests` object records `mode`, `checkpoints` and
`last_sha256`. Checkpoints include index 0 when present.

* In `declared` mode, `hashed_events` is 0. The `unchecked` list retains
  `input_trace`. No independent trace was read.
* In `rehashed` mode, `hashed_events` equals `last_index`. The
  `trace_events` count includes any validated suffix beyond an explicit
  cutoff. The `unchecked` list names `engine_inputs` instead of `input_trace`.
  Unsampled book states, fills and execution outcomes remain unchecked.
