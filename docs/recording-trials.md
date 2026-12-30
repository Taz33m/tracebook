# Check a command mapping against a native engine

The trial uses both historical sessions in the pinned
[PythonMatchingEngine benchmark](https://github.com/Surbeivol/PythonMatchingEngine/blob/f94150294a85d7b415ca4518590b5a661d6f9958/tests/performance.py).
One reviewed mapping covers both files. Only the symbol supplied by the session
changes. Both files were inspected during development.

| Session | Commands | New | Reduce | Cancel | Ordered fills | Open at end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ANA | 27,056 | 13,604 | 2,019 | 11,433 | 996 | 0 |
| SAN | 275,120 | 145,021 | 7,889 | 122,210 | 12,812 | 0 |

In a live run, the gateway and the recording translator agreed on all 302,176
commands. The two matchers produced the same 13,808 fills in the same order.
The [expected digests](../integrations/recording_trials/expected.json) cover
the command sequence and ordered fills separately.
To measure time and memory for inspection, comparison and translation, run
the [recording scale trial](recording-scale.md).

## Run a local check

Run from a Tracebook checkout with the project installed. The trial reads a
separate checkout of [PythonMatchingEngine at the pinned revision](https://github.com/Surbeivol/PythonMatchingEngine/tree/f94150294a85d7b415ca4518590b5a661d6f9958).
It never downloads inputs. To prepare a fresh local copy, run the first four
commands once. If you already have that revision, set `upstream` to its path.

```bash
upstream=$(mktemp -d)
git clone --depth 1 --no-checkout https://github.com/Surbeivol/PythonMatchingEngine.git "$upstream"
git -C "$upstream" fetch --depth 1 origin f94150294a85d7b415ca4518590b5a661d6f9958
git -C "$upstream" -c core.autocrlf=false checkout --detach FETCH_HEAD

python -m integrations.recording_trials "$upstream" --session ana
python -m integrations.recording_trials "$upstream"
```

The default `pinned` mode requires only Tracebook and the two unmodified
CSV files for a full run. It checks the input lengths and SHA-256 digests,
inspects the operation vocabulary, translates every command, and replays
strict FIFO. It compares the resulting command and fill digests, operation
counts and final active order counts with the saved native evidence.
A missing or changed input fails before any comparison.

## Rebuild the independent evidence

The optional modes execute upstream Python code. Use a trusted checkout and
a separate environment with the upstream runtime dependencies. The verified
run used Python 3.12.10, NumPy 2.6.0, pandas 3.1.2 and PyYAML 6.0.5.

```bash
python -m integrations.recording_trials "$upstream" --mode oracle
python -m integrations.recording_trials "$upstream" --mode live
```

The runner stages only [hash-verified modules and configuration](../integrations/recording_trials/runtime.py)
and the verified CSV bytes in a temporary directory. The upstream
[gateway](https://github.com/Surbeivol/PythonMatchingEngine/blob/f94150294a85d7b415ca4518590b5a661d6f9958/marketsimulator/gateway.py)
reads the CSV with its own pandas loader. The trial discards the gateway's
warm-up book and dispatches every loaded row once in file order to a fresh
[order book](https://github.com/Surbeivol/PythonMatchingEngine/blob/f94150294a85d7b415ca4518590b5a661d6f9958/marketsimulator/orderbook.py).
This includes the opening commands and all rows at the last timestamp.
There are no simulated user orders.

- `oracle` observes the actual arguments to `send`, `modif` and `cancel` and
  rebuilds both digests. It checks them against the committed evidence
  without invoking the recording mapper. The observed commands use Tracebook's
  common event schema and canonical JSONL encoder.
- `live` also compares each translated field against the observed call and
  each Tracebook fill against the upstream execution tape. A fill contains
  the triggering command number, buy and sell source IDs, price and quantity.
  The trial uses a 0.0001 tick on the Tracebook side to cover both input grids.

Live mode must detect three deliberately wrong but structurally valid reviews.
Reversed side codes and a shifted timestamp origin both fail on command 1.
Mapping a quantity decrement as replacement fails on command 21 for ANA
and command 139 for SAN. The report records these positions under
`detected_at_event`.

With the same dependencies installed, `just recording-check "$upstream"`
runs the live comparison used in CI. The PythonMatchingEngine workflow
retains `recording-results.json` alongside its conformance reports. Each
session includes counts, fingerprints and the first event caught by each
deliberately wrong mapping. The artifact omits the command rows.

## Inspect and reuse the review

```bash
work=$(mktemp -d)
capture="$upstream/data/historic_orders/orders-ana-2019-5-23.csv"
tracebook-conformance record inspect "$capture" --input-format csv-semicolon \
  --operation-field /ordtype --output "$work/draft.json"
python -m integrations.recording_trials "$upstream" --session ana --mode mapping \
  > "$work/reviewed.json"
tracebook-conformance record check "$capture" --input-format csv-semicolon \
  --mapping "$work/reviewed.json" --output "$work/report.json"
digest=$(python -c 'import json,sys; print(json.load(sys.stdin)["trace_sha256"])' < "$work/report.json")
tracebook-conformance record translate "$capture" --input-format csv-semicolon \
  --mapping "$work/reviewed.json" --expect-trace "$digest" --output "$work/ana.jsonl"
```

Here `ordtype` names the command. `uid` identifies an order. The review maps
the strings `True` and `False` to buy and sell and supplies the known limit
instruction. `modif` removes the stated quantity while retaining priority.
Cancellation uses only the ID, even when a quantity is present. The timestamps
lack offsets, so both paths measure nanoseconds from local session midnight
without assigning a time zone.

The evidence covers two files from one engine on one trading day. It does
not test every intermediate book state, rejection behavior, alternative tick
grids, self-trade prevention, user latency or other engines. For a new source,
start with [recording inspection and a separate review](recording.md).
