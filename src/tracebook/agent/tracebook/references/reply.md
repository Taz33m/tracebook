# Return a case reply

Expect `tracebook.agent_case`, schema 1. Match the originating version and requested task. Read `reply_shape` as a schema with placeholders. Never send the placeholder text. Do not modify the case to make a response pass.

- Copy the exact `case_id` and task. Use `tracebook.agent_reply` and integer schema version 1.
- For **every** supplied capture, copy the source digest and integer counts, the entire violations histogram and the first example’s physical line as `first_line`. For a clean capture use JSON null and an empty histogram. The example list can be truncated. Never derive totals by counting examples.
- **Explain** the earliest contradiction, or describe what a clean sample covers. **Review** both sides, distinguishing changed observations from missing evidence. Neither task includes a proposal.
- **Regression** adds only `proposal`. Select a new integral offer from 4 through 64. Set total to the offer plus one and display to one. Explain how many peaks trade and why a one-lot witness sell matters. The CLI generates Go from this data. Never embed source code, a command, an approval flag or a claimed outcome.

Save one JSON object as `reply.json` in the agreed workspace without overwriting an existing file. Return reasoning separately. With MCP, send the file’s UTF-8 text as the `reply_json` argument to `check_reply`. Review any inconsistency against the source. Do not repeatedly guess values.

## Independent verification

From the original environment, repeat the same task, input paths, revisions, control and row disclosure options used to generate the case. Without them, the default is the public regression. A packet alone cannot prove the original private recording. Never reconstruct a private source from redacted fields.

For the public regression, preview the generated test with

```sh
tracebook agent verify reply.json --test-out status_test.go
```

Only the bundled regression supports native execution. For that task, when requested, run

```sh
tracebook agent verify reply.json --run-native --output receipt.json
```

The command builds the pinned third-party Go modules locally and may fetch dependencies. It accepts data only. Report actual results for each original and local correction, including the two unchanged controls. Exit 2, a compiler failure, a missing pin or a mismatched case is **incomplete**. A successful recorded-only check says nothing about native execution or the quality of the prose. A supplied receipt is a claim until reproduced.
