# Connect to agent

A coding agent can investigate one recording, compare two revisions or
propose a new iceberg regression. Tracebook independently recomputes the
reported findings. A separate, explicit command runs the native test.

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

All three JSON types carry integer `schema_version` 1.

| Artifact | Checked contents |
| --- | --- |
| `tracebook.agent_case` | Version, task, scope, source metadata, captures, brief, reply shape and case ID. The ID hashes the sorted, ASCII-escaped, two-space indented JSON with a final newline before adding `case_id`. |
| `tracebook.agent_reply` | Exactly the requested task and case ID, plus findings for every capture. Each finding contains the original digest, observation and inconsistency counts, full violations histogram and first inconsistent physical line or null. Only a regression adds `proposal`. |
| `tracebook.agent_verification` | Case and raw reply digests, version, task, origin, verified findings and scope. A generated test adds its digest and proposal. Native runs include module checksums, engine source and observation digests, subtest results and expected failing statuses per pin. |

For the bundled regression the offer must be an integer from 4 to 64.
The iceberg total equals the offer plus one, with one displayed. This extends
the observed cases while leaving one executable lot. Tracebook accepts no
agent-written Go, patches, commands or native verdicts in a reply.

Verification exits 0 on a match and 2 for invalid, incomplete or mismatched
evidence, failed native checks or I/O errors. A `recorded_observations`
receipt covers the supplied facts. A `native_regression` receipt requires
the independent run. Neither proves the author of the reply or grades prose.
If a case is stale, inspect the revision, exact bytes, version, task and
disclosure options before creating a new one. Never relabel an old reply.
