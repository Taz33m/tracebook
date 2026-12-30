# Find the first missing price or order

An adapter can pass [all 21 doctor cases](starter-coverage.md) while
showing only three prices. Run `probe-depth` against a built candidate
to measure how far its visible queues agree with the reference. No
generated project or trace is required.

```sh
tracebook probe-depth --candidate ./adapter
tracebook probe-depth --levels 32 --orders 64 --json --save-trace first.jsonl \
  --candidate ./adapter
```

Put probe options before `--candidate`. Everything after it belongs to
the adapter. The four measurements run in order, each in a fresh process
with the same reported engine identity.

| Measurement | Insertions | If only the front of the queue is visible |
| --- | --- | --- |
| `bids-levels` | 100, 100.25, 100.50, … | The oldest bid at 100 disappears. |
| `asks-levels` | 100, 99.75, 99.50, … | The oldest ask at 100 disappears. |
| `bids-orders` | Bids at 100 in FIFO order | The newest bid disappears. |
| `asks-orders` | Asks at 100 in FIFO order | The newest ask disappears. |

Both limits default to 16 and accept integers from 1 through 256.
Each order has size 1 and a distinct owner. IDs descend from 1000
so sorting by ID can expose a priority error. Each run uses the symbol
`DEPTH` and the default FIFO configuration. Tracebook checks the outcome
and trades, requests a snapshot after each successful resting insertion,
and verifies its order count and hash against the event observation.

At most 1,024 events and 1,024 snapshot requests run sequentially.
Full queues grow with each insertion, so the total number of rows read
grows quadratically. `--timeout` defaults to five seconds per candidate
response. The whole probe can take longer.

## Reproduce a three-price view on a real book

From a Tracebook checkout with this version installed, follow the
[PythonMatchingEngine setup](scaffold-python.md#reproduce-the-integration-result)
through the detached checkout of `f94150294a85d7b415ca4518590b5a661d6f9958`.
Keep that shell and its `work` directory. Compare the full reader with a
[reader](../integrations/adapter_depth/top_prices.py) that asks the native
[`top_bidpx` and `top_askpx` methods](https://github.com/Surbeivol/PythonMatchingEngine/blob/f94150294a85d7b415ca4518590b5a661d6f9958/marketsimulator/orderbook.py#L609-L638)
for three prices and walks every order at each returned price.

```sh
export PYTHONPATH="$work/upstream"
tracebook probe-depth --candidate python -m integrations.scaffold_python.engine
tracebook probe-depth --levels 8 --orders 12 --save-trace "$work/bids.jsonl" \
  --candidate python -m integrations.adapter_depth.top_prices --levels 3
tracebook run "$work/bids.jsonl" \
  --candidate python -m integrations.adapter_depth.top_prices --levels 3
```

The full reader passed all four measurements through 16. The next
command returned 1 with these results.

```text
DIFFERENT  bids-levels  last pass 3  requested 8  first failure at event 4
  The queue matches up to missing order 1000 at 100. Cause unknown.
  $.state.books[0].bids  candidate resting orders or queue priority differ from the reference
  expected 4  observed 3
DIFFERENT  asks-levels  last pass 3  requested 8  first failure at event 4
  The queue matches up to missing order 1000 at 100. Cause unknown.
  $.state.books[0].asks  candidate resting orders or queue priority differ from the reference
  expected 4  observed 3
PASS       bids-orders  last pass 12  requested 12
PASS       asks-orders  last pass 12  requested 12
```

Replay reproduced the bid difference at event 4. Asking the same API for
five prices moved both failures to event 6. Both queues still passed
through 12 orders. The requested view explains this result. The probe
alone cannot tell whether the binding omitted an order or the engine
lost it. The trial uses private linked lists to enumerate actual orders.

For a contrasting queue result, this [synthetic reader](../integrations/adapter_depth/control.py)
keeps all orders and returns just the first three per ask price. It
supports one-sided limit insertions only.

```sh
tracebook probe-depth --levels 8 --orders 12 \
  --candidate python -m integrations.adapter_depth.control --side SELL --orders 3
```

Only `asks-orders` differs. Order 997 is missing at event 4.

## Interpret the result and replay a failure

- **Exit 0** means every event matched within the requested range.
  These one-sided workloads leave executions, mixed books, other symbols
  and deeper queues untested. They do not change either doctor suite.
- **Exit 1** means a semantic difference. Each measurement stops at
  its first difference. `missing_tail` requires a prior pass and an
  otherwise matching queue missing exactly its last row. A rejection,
  changed priority or a failure at the first insertion can prevent any
  depth inference. Inspect the reported divergence first.
- **Exit 2** indicates a setup or operational error. A timeout, changed
  candidate identity, failed shutdown or contradiction between observation
  and snapshot stops the probe. Remaining cases appear in `skipped`.

In the JSON report, each row in `checks` records `last_pass` and
`first_failure` as one-based event positions. A missing baseline or
event position is `null`. When available, `observed` counts distinct
prices and orders on the tested side of the latest snapshot.

The top-level `first_failure` describes the first failed sequence in
measurement order, including its event count and SHA-256. With
`--save-trace`, supply a new `.jsonl` or `.ndjson` path in an existing
directory. Existing paths are refused. A pass or startup failure alone
writes nothing. An event failure saves inputs through the attempted
event. A shutdown-only failure saves the whole attempted sequence.

Use `tracebook run` with the original candidate options to replay the
saved inputs. A regular run can defer snapshot reads until a divergence
or the end. To reproduce the same read schedule, repeat `probe-depth`
with the original limits and omit `--save-trace`.

## Check the existing study control

The [pinned Go trial](../tests/test_scaffold_depth_native.py) reruns the
existing [starter study](starter-coverage.md) control without changing
its traces. Intrepid v0.26.0 passed all four default measurements with
and without the clean wrapper. The injected `three-level-cap` wrapper
passed 11/11 and 21/21 doctor cases, then lost the fourth price on each
side. Both single-price queues reached 16. This limit belongs to the
test wrapper.

With the [Go modules](../integrations/intrepid_orderbook/go.mod) already
cached and the Python checkout above available, run both native trials
from the Tracebook repository root.

```sh
TRACEBOOK_TEST_DEPTH_GO=1 PYTHON_MATCHING_ENGINE_PATH="$work/upstream" \
  python -m pytest -q tests/test_scaffold_depth_native.py
```
