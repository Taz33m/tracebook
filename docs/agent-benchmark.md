# Does Tracebook help a coding agent?

On a small engine, not much. We gave Claude Opus 5.6 the same matching-engine
defects with and without Tracebook. It found every one both ways, and its
times were too close, over too few runs, to show a speedup.

Tracebook alone, with no agent, found five of the six defects in 0.5 to 3.3
seconds each and raised no false alarm. It missed the sixth because it has no
stop orders.

## What we tested

The engine is [geseq/orderbook](https://github.com/geseq/orderbook), a Go
matching engine. Two defects are real and were open upstream when the runs
took place. We added the other four. The engine's own tests pass on all six.

| Case | Defect |
| --- | --- |
| `real-fok` | A fill-or-kill order that needs two price levels trades too little ([#33](https://github.com/geseq/orderbook/issues/33)) |
| `real-stop` | Stop orders are released before their trigger ([#34](https://github.com/geseq/orderbook/issues/34)) |
| `ioc-sell` | The unfilled part of an immediate-or-cancel sell rests in the book |
| `fok-price` | The fill-or-kill check counts quantity beyond the limit price |
| `amend-total` | Shrinking an order leaves the price level's total too high |
| `amend-middle` | Shrinking an order in the middle of a queue sends it to the back |

Each run was a new thread at the `xhigh` effort setting, with one attempt and a
20-minute limit. The
Tracebook arm also got the command line tool, the skill and a working adapter.
A script scored every submitted test on the defective and the corrected
engine, and a separate agent checked every transcript for broken rules. It
found none.

## Part 1: the correct results are known

Agents got a 400-command log with the correct and the observed results, and
had to return a Go test for the defect.

| | Without Tracebook | With Tracebook |
| --- | ---: | ---: |
| Working tests | 6 of 6 | 6 of 6 |
| Mean time | 53 s | 48 s |
| Runs that checked the engine with Tracebook | – | 0 of 6 |

No agent chose to use Tracebook, so the times say nothing about it. Comparing
the two sets of results and reading the code was enough.

## Part 2: only the engine

We designed this part after seeing part 1. Agents got the engine alone, were
told it might have no defect, and could submit up to three findings. The
Tracebook arm was told to start with a campaign. A corrected engine served as
a control.

| | Without Tracebook | With Tracebook |
| --- | ---: | ---: |
| Defects found | 6 of 6 | 6 of 6 |
| False alarms | 0 | 0 |
| Mean time | 254 s | 213 s |
| Range | 163 to 382 s | 168 to 251 s |

The Tracebook run was faster in six of seven pairs. With one run per cell that
could be chance. The transcripts do not show a clear mechanism either: a
campaign pointed to the defect first in two of the six runs, the code came
first in three, and one was too close to call.

Every agent also wrote its own reference model and compared it with the
engine on random orders. That is the job Tracebook does.

### Two more defects in the original engine

Agents reported two defects that we had not planted. Both are in the original
engine, including the control:

- Cancelling a stop order that has already fired crashes the engine. We
  reported it as [#35](https://github.com/geseq/orderbook/issues/35).
- A stop sell placed before the first trade executes at once. Another user had
  reported this in [#18](https://github.com/geseq/orderbook/issues/18), and we
  added a test case.

The agents found both by reading the code, and both involve stop orders, which
Tracebook does not cover. The maintainer had not replied when this page was
written.

## Tracebook without an agent

`tracebook campaign --profile fifo-full-v1 --seed 42 --traces 20
--events-per-trace 300`, run once on each engine:

| Case | Detected | Time | Events left after shrinking |
| --- | --- | ---: | ---: |
| `ioc-sell` | Yes | 0.5 s | 1 |
| `amend-middle` | Yes | 1.8 s | 4 |
| `real-fok` | Yes | 2.7 s | 14 |
| `fok-price` | Yes | 3.1 s | 4 |
| `amend-total` | Yes | 3.3 s | 4 |
| `real-stop` | No | 4.9 s | – |
| Corrected engine | No | 5.0 s | – |

We knew these detections before writing the protocol. The times leave out
writing the adapter, which is a real cost. Three events are enough to show
`real-fok`, so the shrinking can improve.

## What this means

A strong agent can review an engine of this size without Tracebook. Use
Tracebook for what an agent's one-off review does not give you: the same check
on every commit, in seconds, against a reference that other engines are
checked against too.

## Limits

- One engine, one model and one run per cell.
- The engine's core is small enough to read in full. We did not test a large
  codebase.
- The transcripts are not in the kit. You cannot use it to check the times, the
  rule review, or how an agent found a defect.
- No person took part, so this does not compare Tracebook with an engineer.
- We make Tracebook, chose the cases and wrote the prompts. We left out three
  other added defects that the engine's own tests caught, and one that looped
  or changed nothing.

## Check it yourself

The [benchmark kit](../integrations/agent_benchmark) holds both protocols, the
prompts, the defects, the logs, all 51 submitted tests and the results of each
run. One script rebuilds the engines and scores everything again:

```sh
python integrations/agent_benchmark/rescore.py --campaigns
```
