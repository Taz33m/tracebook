# Connect to agent

A coding agent can investigate one recording, compare two revisions or
propose a new regression for your own engine. Tracebook independently
recomputes the reported findings. A separate, explicit command runs the
proposal on the original and corrected builds.

## First case

If upgrading an environment with the legacy 0.5.x simulator, first run
`python -m pip uninstall -y tracebook-sim`.

Start in an empty working directory with a Python 3.10–3.13 environment.
With the [Codex CLI](https://developers.openai.com/codex/cli/) already
configured, run

```sh
python -m pip install "tracebook-conformance[agent]==1.1.1"
tracebook agent connect --launch codex
```

The session starts with the public iceberg case selected. Tracebook passes
the MCP configuration to this invocation only. The agent receives the task
and can read the evidence through `get_case`, check a reply and save
`reply.json` in the working directory. Review the proposed quantities and
reasoning. After the session, run

```sh
tracebook agent verify reply.json --test-out status_test.go
tracebook agent verify reply.json --run-native --output receipt.json
```

The first command checks the reply and emits a reviewable Go test without
building it. The second regenerates the test from validated data. It needs
Go 1.24+ and access to the pinned modules through the Go cache or network.
Each original should fail the three known status assertions plus the new
case. No-cross and complete-fill controls must stay green. All six cases must
pass with the local correction on **each** pin. A build error never counts
as a reproduced failure.

## Install the skill

The [skill](../src/tracebook/agent/tracebook/SKILL.md) is bundled with
the base wheel. Install into a fresh skill directory, then start a new session.

```sh
tracebook agent skill "${CODEX_HOME:-$HOME/.codex}/skills"
```

Try “Use $tracebook to review the connected case and return a verified
reply.json.” For a project-local installation use
`tracebook agent skill .agents/skills`. Existing skill directories and
output files are preserved. Extract a newer copy to a temporary parent and
compare it before replacing a customized skill.

## Choose a connection

- **Local page** — run `tracebook agent connect --format html --output case.html`
  and open the file. Choose a task, inspect the evidence, then copy the launch
  command or download the case. Drop `reply.json` on the page to compare its
  decoded fields. Use the CLI for authoritative validation, including duplicate
  JSON keys.
- **Another MCP client** — `tracebook agent connect` prints JSON for a local
  stdio client. `--format codex` prints TOML. Merge just the server entry into
  your client settings. Keep the indicated Python environment installed.
  Ask the agent to call `get_case`, follow the task and check its reply.
- **Portable or offline** — `tracebook agent export --output case.json`.
  Give the reviewed file to the agent of your choice. Ask for `reply.json`
  matching its `reply_shape` and a separate explanation. Export, the panel,
  skill extraction and local verification need no MCP dependencies.

Only the optional MCP server requires the `agent` extra. It offers one
[resource and two tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)
over stdio. The resource `tracebook://case/current` and `get_case` expose
the same frozen snapshot. `check_reply` takes one string called `reply_json`.
Neither tool accepts paths, runs an engine or writes a file. The generated
configuration includes `--expect` so a restarted server refuses a changed case.
Regenerate the configuration after changing scope or upgrading.

## Bring a recording

Supply [native order-state JSONL](order-state.md) up to 1 MiB per file
and a full, lowercase 40- or 64-digit revision for each. From a POSIX
shell with the two revision variables set, use the same options throughout.

```sh
set -- --task review --input affected.jsonl --revision "$ORIGINAL" \
  --control control.jsonl --control-revision "$CONTROL"
tracebook agent export "$@" --output review.json
tracebook agent connect "$@" --launch codex
tracebook agent verify reply.json "$@" --output review-receipt.json
```

For one file omit both control flags and use `--task explain`. The default
for custom input is explanation. The default with no input is the public
iceberg regression. Revisions on custom recordings are caller-supplied
labels. An exact match cannot establish how the recording was captured or
whether a correction caused the difference.

## Bring two builds

Use this when you have an engine with a known failure, a build that fixes it
and an [adapter](adapters.md) for each. The engine can be in any language.
The agent proposes a new order sequence. Tracebook runs it on both builds
and accepts it only if the original fails the same way and the correction
passes.

This is available on `main` ahead of the next package release. From a
checkout, run `python -m pip install -e ".[agent]"`.

Start from a trace of at most 64 events that fails only on the original. If
yours is longer, shrink it first and use the new file. Give `minimize` the
same matching options as the commands below.

```sh
tracebook minimize long.jsonl --events-output failing.jsonl \
  --control-cmd "./adapter-after" --candidate-cmd "./adapter-before"
```

Then use the same options throughout.

```sh
set -- --trace failing.jsonl --include-rows \
  --original-cmd "./adapter-before" --corrected-cmd "./adapter-after"
tracebook agent connect "$@" --launch codex
tracebook agent verify reply.json "$@" --run-native \
  --test-out regression.jsonl --output receipt.json
```

Each command, including `connect`, runs both adapters to rebuild the case.
`--include-rows` is required because the agent receives every order in the
trace, both builds' results and the engine name, version and revision that
your adapters report. Check that those contain nothing private. The case
omits your commands and file paths, but the printed MCP settings include
them. Commands run in the current directory unless you pass `--workdir`. Add `--self-trade-policy`, `--algorithm`, `--tick-size` or
`--quantity-decimal-places` if your engine needs them.

| Verdict | Meaning | Exit |
| --- | --- | ---: |
| `verified` | The original fails with the same symptom. The corrected build passes. | 0 |
| `repeats_supplied_failure` | The proposal contains the supplied failure, possibly relabelled or padded. | 1 |
| `undecided` | The check for a repeat did not finish. Shorten the proposal or the supplied trace. | 1 |
| `not_reproduced` | The original passes the proposal. | 1 |
| `different_symptom` | The original fails another way, which may be another defect. | 1 |
| `both_builds_fail` | The corrected build fails too. | 1 |
| `corrected_build_fails` | Only the corrected build fails. | 1 |

`--test-out` writes a file only for a verified proposal. To keep checking it,
run the command below with the same matching options and require the case's
`status` to be `fixed`. Exit 0 alone is weaker, because `compare` also
succeeds when both builds pass.

```sh
tracebook compare regression.jsonl \
  --baseline-cmd "./adapter-before" --candidate-cmd "./adapter-after"
```

Every completed run leaves a receipt with the verdict, both engine
identities, both results and a SHA-256 digest of the executable and script
paths on the two command lines. When only the original fails, and with the
right symptom, `essential` also counts the orders the failure needs.
Libraries those files load are not covered. For a verified proposal,
`compared_with_supplied` says how new it is.

| Value | The orders the failure needs |
| --- | --- |
| `different_pattern` | Do not contain the supplied pattern of operations, sides and order types. |
| `extends_pattern` | Contain that pattern at other prices or sizes, plus orders they need. |
| `resized` | Are that pattern at other prices or sizes. This adds little. |

The symptom says what happened, such as `different queue order` or
`same quantity, allocated differently`. A match does not prove that two
failures share a root cause. Each
build stops at its first difference from the
[reference rules](conformance.md), so a known rule difference can hide a
later defect. For example, an engine that rejects an unfillable fill-or-kill
differs there first, and a queue error caused by that order stays hidden.

## Before you share a case

Review disclosure before connecting. The summary includes source hashes,
revisions, counts and up to ten examples with quantities, line numbers and
statuses. Identifiers, symbols, sessions and source paths are omitted.
`--include-rows` exposes the full JSONL and identifiers. The printed JSON and
TOML settings contain the path to your Python. The page for the public case
contains no local paths. A page for your own recording includes its location.
Share only an approved export. An MCP
client can send the selected data to a model provider and may independently
have other filesystem or process permissions. Use a separate workspace and
appropriate client settings. No provider account is needed to export or
verify. The native runner executes third-party Go in a temporary directory
with your user permissions. This is not an OS sandbox.

## Contracts

All three JSON types carry an integer `schema_version`. It is 1 for the
bundled case and recordings, described in this table, and 2 for
[two builds](#two-builds-schema-2).

| Artifact | Checked contents |
| --- | --- |
| `tracebook.agent_case` | Version, task, scope, source metadata, captures, brief, reply shape and case ID. The ID hashes the sorted, ASCII-escaped, two-space indented JSON with a final newline before adding `case_id`. |
| `tracebook.agent_reply` | Exactly the requested task and case ID, plus findings for every capture. Each finding contains the original digest, observation and inconsistency counts, full violations histogram and first inconsistent physical line or null. Only a regression adds `proposal`. |
| `tracebook.agent_verification` | Case and raw reply digests, version, task, origin, verified findings and scope. A generated test adds its digest and proposal. Native runs include module checksums, engine source and observation digests, subtest results and expected failing statuses per pin. |

### Two builds, schema 2

| Artifact | Checked contents |
| --- | --- |
| `tracebook.agent_case` | `trace` and `matching` rules, `origin` with both engine identities, one result per build in `captures`, `symptom`, and `at_failure` with the trades and book from the reference and the original where they first differ. The ID is computed the same way. |
| `tracebook.agent_reply` | The case ID and task, `findings` copied from `captures`, and `proposal.events` with 1 to 64 orders of at most 4,096 bytes each. |
| `tracebook.agent_verification` | The same identities and digests, the normalized proposal, its digest in `test_sha256`, and `paired_run`. That field is null until `--run-native` runs the proposal. |

### What verification accepts

For the bundled regression the offer must be an integer from 4 to 64.
The iceberg total equals the offer plus one, with one displayed. This extends
the observed cases while leaving one executable lot. Tracebook accepts no
agent-written Go, patches, commands or native verdicts in a reply.

Verification exits 0 on a match and 2 for invalid, incomplete or mismatched
evidence, failed native checks or I/O errors. An engine pair exits 1 when
both builds ran and did not support the proposal. A `recorded_observations`
receipt covers the supplied facts. A `native_regression` or
`paired_regression` receipt requires the independent run. Neither proves the author of the reply or grades prose.
If a case is stale, inspect the revision, exact bytes, version, task and
disclosure options before creating a new one. Never relabel an old reply.
