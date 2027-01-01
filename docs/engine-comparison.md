# Three matching engines on the same orders

All three Go bindings preserved queue order on four targeted checks.
Only two agreed with Tracebook on every generated trace. The difference
appears even with two orders. An ask rests at 100.01 and a buyer bids
100.02. Intrepid and Geseq trade at the resting price. Crypton reports
100.02 under the [funding convention used here](scaffold-go-trials.md#how-the-two-bindings-work).

| Engine and pin | Starter checks | Queue subset | Limit traces | Decimal traces | Partial-fill traces | Binding lines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Intrepid v0.26.0](../integrations/scaffold_go/engine.go) | 21/21 | 4/4 | 25/25 | 25/25 | 25/25 | 112 |
| [Geseq 088c6cfe](../integrations/scaffold_go/geseq/engine.go) | 21/21 | 4/4 | 25/25 | 25/25 | 25/25 | 174 |
| [Crypton v0.3.11](../integrations/scaffold_go/crypton/engine.go) | 19/21 | 4/4 | 0/25 | 0/25 | 0/25 | 170 |

The queue subset counts `fifo`, `file-priority`, `partial-reduce` and
`smaller-replace` within the [21 starter checks](starter-coverage.md).
Crypton differs on `cross-buy` and `cross-replace`. This measures agreement
with a specific maker-price contract. A venue can intentionally use another
pricing rule.

## Reproduce the table

From the 0.9.0 source tree with a fresh Python 3.10–3.13 environment,
Go 1.24 or newer, Bash and Just, run the following. The command downloads
locked Go modules, builds and executes native code and compares the entire
result with the [saved JSON](../integrations/scaffold_go/comparison.json).
It also runs the [separate iceberg regression](case-studies/iceberg-status.md).

If upgrading an environment with `tracebook-sim` 0.5.x, first run
`python -m pip uninstall -y tracebook-sim` to remove the legacy package.

```sh
python -m pip install "tracebook-conformance==0.9.0"
just go-comparison
```

For the current checkout use `python -m pip install .` in a fresh
environment. Its iceberg regression now calls [`check-state`](order-state.md),
which the 0.9.0 wheel predates. After downloading the
modules, run `python -m integrations.scaffold_go.compare` to print fresh
JSON alone. The [driver](../integrations/scaffold_go/compare.py) uses
each integer seed from 42 through 66 directly for each profile, with 200
events per trace. This differs from a qualification campaign, which derives
its seeds and stops at the first failing trace. Every binding gets the same
inputs. Each trace stops at its first difference, then the next starts with
a fresh process. The per-profile digest hashes the 25 raw SHA-256 trace
digests in seed order. Operational errors abort the comparison.

Intrepid and Geseq each compared 15,000 events. Crypton compared 393 limit,
531 decimal and 393 partial-fill events before the per-trace stops. On seed
42 its first decimal difference occurs at event 80, with an execution at
100.01 against a reference price of 99.98. A [two-order input](../integrations/scaffold_go/crypton/regressions/crossing-buy.jsonl)
isolates the same pricing rule.

## Where the comparison stops

- **Precision.** All three bindings matched the rejection of
  `0.0000000000006` and the reduction of 1.25 by 0.25 with zero-place
  reporting. All rejected `1.0000000000003` while the reference accepted it.
  The bindings require exact native lots, six places for Intrepid and
  Crypton and twelve for Geseq. These [three probes](scaffold-go-adoption.md#where-the-translations-disagree)
  sit outside the generated profiles.
- **Integration effort.** Lines count the physical Go lines in each
  `engine.go`, including comments and blanks. All use 1,186 additional
  generated runtime lines. Tests and module manifests are excluded.
  This measures code supplied by the integrator. It cannot tell us how
  long a new engineer would need.
- **Scope.** The bindings share conversion and lifecycle code. The results
  apply to these integrations and inputs only. They do not establish
  performance, operational readiness or support for other order types.
  The [native iceberg test](case-studies/iceberg-status.md) shows why a
  separate check matters.
