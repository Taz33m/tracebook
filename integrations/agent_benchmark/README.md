# Agent benchmark kit

Everything needed to check the results in
[Does Tracebook help a coding agent?](../../docs/agent-benchmark.md)

| Path | Contents |
| --- | --- |
| `protocol-1.md`, `protocol-2.md` | The rules, written before the runs they cover |
| `prompts/` | The exact text each agent received |
| `patches/` | The corrected engine and the six defects, against geseq/orderbook `088c6cf` |
| `logs/` | The order log and both sets of results that part 1 agents received |
| `submissions/` | Every submitted test, as sent. `21-2` is run 21, finding 2 |
| `runs.csv`, `campaigns.csv` | Results of the agent runs and of Tracebook alone |
| `replay.go.txt`, `adapter.go.txt` | The log replayer and the Tracebook adapter the agents received |

## Score the submissions again

You need Git, Go and a source checkout of Tracebook.

```sh
python integrations/agent_benchmark/rescore.py
python integrations/agent_benchmark/rescore.py --campaigns
```

The first command clones the engine, applies the patches and runs every
submitted test on the defective and the corrected build. The second also runs
Tracebook's own campaign on each build. Both exit 1 if any result differs from
the tables. Times are not checked.

`patches/other-defects.patch` fixes two further defects that the agents found
in the original engine. A submitted test counts under `other_defects` only if
it fails without that patch and passes with it.

The patches, the adapter and the tests are for geseq/orderbook, which is MIT
licensed. See `patches/LICENSE-geseq.txt`.
