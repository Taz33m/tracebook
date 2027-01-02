# Check native order state

A matcher returns `FILLED`. Its order object says `NEW`, and one lot
still rests on the book. Which observation should the caller trust?

`tracebook check-state` reads a JSONL capture from one engine. It checks
the reported status against the order, cumulative trades and an independent
read of the resting book. It needs no adapter, reference engine or live
connection. The [iceberg regression](case-studies/iceberg-status.md) shows
how to collect these values from the Go API.

## Try the two recordings

If upgrading an environment with the legacy 0.5.x simulator, first run
`python -m pip uninstall -y tracebook-sim`.

Use a fresh Python 3.10–3.13 environment. The installed wheel includes all
four recordings, so the demo needs no working tree or network.

```sh
python -m pip install "tracebook-conformance==1.1.0"
tracebook demo
tracebook demo --sample affected | tracebook check-state -
```

`tracebook demo --json` returns `tracebook.native_demo` schema 1. It binds the
tool version to four named capture reports, their digests, engine pins and
variants. Exit 0 means all expected outcomes reproduced, including the known
failure. An unexpected verdict exits 1. Missing or altered recordings exit 2.
The demo checks saved data. Use the native commands below to rerun engines.

The [original capture](../integrations/scaffold_go/iceberg/affected.jsonl)
exits **1**. The first of three inconsistent observations reads

```text
line 2  X order 2  session first_peak
  result FILLED  order NEW  resting 1
  total 2  filled 1  remaining 1  withdrawn 0
  status_disagreement, terminal_resting, terminal_remaining
```

The [control](../integrations/scaffold_go/iceberg/control.jsonl) exits
**0**. The four quantity fields and the visible book row are identical
in both recordings. Only three reported statuses change.

```sh
tracebook demo --sample control | tracebook check-state - --json
tracebook demo --sample affected | tracebook check-state - --output report.json
```

The second command writes a **new** file before returning 1. Existing
files are preserved. Both CLI names accept the same options. Python callers
can use `tracebook.recording.check_order_state(path_or_binary_stream)`.

## Collect one row per observation

```json
{"session":"first_peak","symbol":"X","order_id":2,"status":"FILLED","order_status":"NEW","total":2,"filled":1,"remaining":1,"resting":1}
```

Capture all fields at the same command boundary, before another command
can mutate the order. Sum only executions for this order, once per fill.
Read its resting quantity from a complete per-order view. Keep these
measurements independent. Deriving the book from the return status would
hide the very discrepancy this check detects.

| Field | Meaning |
| --- | --- |
| `session` | Optional printable name. Use a new session for an independent engine run or a reused order ID. |
| `symbol`, `order_id` | Nonempty printable identifiers without surrounding whitespace. An integer ID and its decimal string share one history. `"07"` stays distinct from `7`. |
| `status`, `order_status` | Command result and native order object, respectively. Map venue values to the states below before checking. |
| `total` | Positive lifetime quantity, including increases. Record reductions as withdrawals. |
| `filled` | Cumulative traded quantity across all slices. |
| `withdrawn` | Cumulative quantity removed without trading. Defaults to zero. Include cancelled lots or the entire refused submission. |
| `remaining` | Open quantity including hidden reserve. Closed orders have zero open lots. |
| `resting` | Positive displayed quantity for this ID, or explicit JSON `null` if absent. A zero-sized row is inconsistent. |

Use decimal numbers or decimal strings in the same units. Positive amounts
must be below 10⁶⁴ and exactly representable with at most 64 fractional
places. All fields except `session` and `withdrawn` are required.

## What the check can establish

- **Quantity.** Filled, remaining and withdrawn must sum exactly to total.
  Total, filled and withdrawn cannot decrease within one history.
- **Live orders.** `NEW` and `PARTIALLY_FILLED` require open quantity and
  a visible row no larger than that quantity. A partially filled order
  needs a trade. A fresh iceberg slice can be `NEW` even after earlier
  slices traded, so both live labels are compatible.
- **Terminal orders.** `FILLED`, `CANCELLED` (also `CANCELED`) and
  `REJECTED` must agree across the two statuses. No open lots or resting
  row may remain. A fill needs a trade, a cancellation needs a withdrawal,
  and a rejection cannot have trades.
- **History.** The first terminal result closes that identity. A later
  fill, changed terminal result, quantity change or reopening is a
  contradiction. Repeated identical observations are allowed.

The checker processes the supplied order of rows. It retains one
observation per identity and the first ten inconsistent examples, with
physical line numbers. Counts cover the entire input. The SHA-256 digest
covers the original bytes, including blank lines. A report may contain
native identifiers, so review it before sharing.

Exit **2** indicates malformed input or an I/O error. Empty captures,
unknown fields or statuses, duplicate keys and lines over 1 MiB are
invalid. An invalid later line prevents a partial verdict. A clean result
only covers the supplied observations. This contract excludes fully
hidden, pending and in-flight orders. It cannot prove completeness,
matching priority or venue support for icebergs.

## Native maker lifecycles

Run `just native-state` from the checkout with Go 1.24+, Node 24, npm and
Tracebook installed. This regenerates each recording, compares it byte for
byte and checks it. The Intrepid test also runs on its two original and
locally corrected revisions.

| Engine | Source of execution status | Live state and visible size |
| --- | --- | --- |
| [Geseq at 088c6cfe](../integrations/scaffold_go/geseq/state/main.go) | Maker trade and cancellation callbacks | Order lookup and a separate native snapshot |
| [nodejs-order-book 11.0.0](../integrations/scaffold_node/state.mjs) | Partial maker, completed maker and cancellation replies | Order lookup and bid rows in the native snapshot |

Both programs submit a five-lot bid and trade two lots. In independent
sessions they fill or cancel the last three lots. Each produces six clean
observations. Neither library keeps an explicit status on a deleted order.
We infer live status from the amount left and distinguish cancellation
from completion using the removal path. These cases check the lifecycle,
arithmetic and visibility. Intrepid separately provides both status fields.
Tests also inject a premature fill and a stale cancelled row into copies
of the clean captures. Those faults are synthetic.
