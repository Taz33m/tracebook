# Part 2: finding a defect with no expected results

Written on 2 January 2027 after part 1 finished and before any part 2 run.
Part 1 gave every agent the correct results, and all 12 runs succeeded with
no use of Tracebook. This part was designed after seeing that, so treat it as
a follow-up question and not as an independent confirmation.

## Question

Given only the engine, does an agent find a matching defect, and does it
raise false alarms on an engine without one?

## Cases

The six engines from part 1, plus the corrected engine as a control. There is
no order log, no expected result and no hint that a defect exists. The prompt
says that there may be none.

## Arms

- **plain:** as in part 1.
- **tracebook:** the same tools as part 1, but the prompt tells the agent to
  run a Tracebook campaign first. In part 1 no agent chose to, so leaving it
  optional would measure preference instead of effect.
- **campaign only:** no agent. `tracebook campaign --profile fifo-full-v1
  --seed 42 --traces 20 --events-per-trace 300`, timed. Its detections were
  known before this protocol: five of six cases, and none on the control.

One run per case and arm, 14 agent runs. Same model and rules as part 1.

## Submissions

Up to three files, `engine/finding1_test.go` to `finding3_test.go`, with one
test each, `TestFinding1` to `TestFinding3`, ordered by confidence. None is a
valid answer.

## Scoring, by script

- **Hit:** a test that fails by assertion on the given engine and passes on
  the corrected one. A case is found if any submitted test is a hit.
- **Other claim:** a test that fails on both engines. It is either a false
  alarm or a defect we did not know about. Each is reviewed by hand against
  the engine's own documentation, and both outcomes are published.
- **Empty:** a test that passes on the given engine or does not build.

Also recorded: minutes, and how many submitted tests were not hits.

## Dated changes

- 2 January 2027, before any part 2 run: the prompt is delivered as `TASK.md` in each
  folder, byte for byte the frozen prompt file. The thread message only says to follow it.
