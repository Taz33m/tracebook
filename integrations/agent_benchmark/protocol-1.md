# Does Tracebook help an agent turn a discrepancy into a regression test?

Written before any run. Changes after the first run go in a dated list at the end.

## Question

An engineer has a 400-command log where a matching engine's results differ
from an independent system's. How long does an agent take to return a native
Go test that catches the defect, and does the test work? Compare the same
agent with and without Tracebook.

## Cases

The engine is geseq/orderbook at 088c6cf with our fixes for issues #33 and
#34 applied. Each case adds back one defect. The engine's own tests pass on
all of them.

| Case | Defect | Source |
| --- | --- | --- |
| real-fok | Fill-or-kill over two price levels trades only the remainder | Real, issue #33 |
| real-stop | Stop orders are released before their trigger | Real, issue #34 |
| ioc-sell | The unfilled part of an immediate-or-cancel sell rests | Seeded |
| amend-total | Shrinking an order leaves the level total too high, which misleads fill-or-kill | Seeded |
| amend-middle | Shrinking an order with others on both sides sends it to the back | Seeded |
| fok-price | The fill-or-kill check counts quantity beyond the limit price | Seeded |

Four seeded candidates were dropped before any run. The engine's own tests
caught three, and the fourth loops or shows nothing on every log tried.

Known before the runs: a standard Tracebook campaign detects five of these.
It cannot detect real-stop, because its protocol has no stop orders.

## Arms

Both get the engine source, its tests, the log, the expected and observed
fills and book, and a tool that replays a log. The Tracebook arm also gets
the CLI, the skill and a working adapter for this engine. The time to write
that adapter is not measured, and it is a real cost of using Tracebook.

Each run is a new thread with the same model, effort and prompt apart from
the Tracebook paragraph. One run per case and arm, 12 in total. Both arms of
a case run at the same time. No agent sees another run.

## Rules for agents

No network, no files outside the folder except the Go toolchain and module
cache, no reading of any other copy of the engine, one submission, and a stop
at 20 minutes. Transcripts are checked afterwards. A run that breaks a rule is
reported and counted as a failure.

## Scoring, by script

A submission succeeds if TestRegression compiles, fails on the defective
engine through an assertion and passes on the corrected engine, three times
each. Panics, timeouts and build errors are failures. No other engine file may
change.

Also recorded: minutes from start to final reply, commands sent to the engine
by the test, and whether the stated cause is right.

## Reporting

Publish every run, including failures and rule breaks. With one run per cell
the results describe these cases only. There is no human arm, so nothing here
compares Tracebook with an engineer working by hand.
