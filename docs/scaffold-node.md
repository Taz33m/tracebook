# Run a JavaScript or TypeScript engine through Tracebook

Install Node.js 24 or newer and keep the Tracebook CLI available.
The generated ESM project runs offline with Node's standard library.

```sh
tracebook scaffold node my-book
cd my-book
node --check engine.mjs
node --test --test-name-pattern=cancel checks.test.mjs
```

The last command should report `engine.mjs: implement cancel`. Follow
the [generated guide](../src/tracebook/scaffold/node/project/README.md)
to fill in the [six hooks](../src/tracebook/scaffold/node/project/engine.mjs).
Start with `submit` and `snapshot`. Test a resting order before translating
executions and order changes.

```sh
tracebook run checks/limit.jsonl --candidate node adapter.mjs
node --test checks.test.mjs
tracebook doctor . --candidate node adapter.mjs
```

## Bring a local recording

From a new directory, supply a representative command log. Inspect
`mapping.json` before trusting operation names, enum codes or units.

```sh
tracebook scaffold node my-project --from-recording requests.jsonl --operation-field /op
```

A draft cannot translate commands until every variant has been reviewed.
The [worked example](../integrations/scaffold_node/README.md) shows
`--reviewed-map`, `--expected`, digest-checked translation and a replay of
the actual journal emitted by a TypeScript order book.

## Numeric boundaries

The [wire reader](../src/tracebook/scaffold/node/project/wire.mjs) keeps
integer tokens as `bigint`. Owners, IDs and timestamps never pass through
a rounded JavaScript number. Responses encode them as JSON numbers. Price
division uses binary64 and ties to even, with a safe integer bound on the
resulting tick count. Decimal quantities convert to integer lots directly
from the JSON spelling. The reader caps numeric tokens at 400 characters
and frames at 16 MiB.

Read live orders in matching priority on each snapshot. The adapter groups
orders by side, sorts symbols by Unicode code point and hashes canonical
state. A rejected mutation remains visible. Use the same source ID for
a marketable order and its fills. Wait for asynchronous operations to
finish before returning from a hook.

## Trial with nodejs-order-book

The [translation](../integrations/scaffold_node/engine.mjs) binds
[fasenderos/nodejs-order-book](https://github.com/fasenderos/nodejs-order-book/tree/419f1c6985a1b97952d73f2dd09a077b8757a4e9)
using the [11.0.0 npm release](https://www.npmjs.com/package/nodejs-order-book/v/11.0.0).
The Git link is the registry's reported `gitHead`. The trial runs the
[locked published packages](../integrations/scaffold_node/package-lock.json).
An independent [pin check](../integrations/scaffold_node/pin.mjs) verifies
installed package contents before loading the engine. The identity covers
these dependencies alone. No upstream code ships in this repository's
Node starter.

| Check | Result |
| --- | --- |
| Native journal replay | All 5 events matched, including the ID 9007199254740993 and owner 9007199254740999. |
| Direct hook checks | 9 of 10 passed. The reduced bid lost its place. |
| Standard doctor | 10 of 11 passed. Order 2 overtook order 1 on event 3 of `reduce`. |
| Extended doctor | 19 of 21 passed. `partial-reduce` showed the same issue on event 4. |

The public `modify` call places an updated order behind its same-price
peers. The binding uses it for partial reductions and replacements. For
a full reduction it cancels the order. It rejects a reduction above the
remaining size before calling the engine. Clearing creates a new native
book for that symbol. The translation keeps source IDs and owners as
strings in the native API. Prices and six-place quantity lots must fit
JavaScript safe integers.

The adapter reports every completed maker in native order, skips the
incoming order when it appears in the completion list and appends a
partial maker using the actual processed quantity. Independent tests
alter maker IDs, drop owners and report false cancellation success to
verify that Tracebook detects each error.

### Repeat the qualifications

Run from the completed [trial directory](../integrations/scaffold_node/README.md).
Both commands should exit with status 1 and write separate failure bundles.
Use new output directories for repeats.

```sh
for profile in fifo-limit-v1 fifo-partial-fill-v1
do
  tracebook qualify --profile "$profile" --suite-version v2 --seed 42 \
    --traces 25 --events-per-trace 200 --max-minimize-runs 20 \
    --candidate-name nodejs-order-book --candidate-revision npm:nodejs-order-book@11.0.0 \
    --candidate-snapshot sha256:7f5080880c01272855ef5c75526e5984b998cc0ebe1a5078f66ce85aefc60700 \
    --output-dir "$profile" --candidate node adapter.mjs
done
```

Both profiles passed 2 of 3 fixed cases. The generated campaigns stopped
early. Each reduced failure contains two same-price asks and a reduction
of the earlier ask. The two runs of each profile produced byte-identical
output directories on this machine.

| Profile | First generated difference | Expected first ask | Observed first ask |
| --- | --- | ---: | ---: |
| `fifo-limit-v1` | Trace 1, event 171 | 9000000001 | 9000000002 |
| `fifo-partial-fill-v1` | Trace 2, event 43 | 9 | 11 |

### Measurement

On macOS arm64 with Node.js 24.23.0, npm 11.21.3 and CPython 3.12.10,
median elapsed time over three fresh CLI invocations was 0.13 seconds
for the five-event replay and 1.23 seconds for the 21 checks. These
measurements include CLI and candidate startup. They exclude installation,
mapping review and implementation. The translation took 80 lines and
the optional dependency check 35 lines, measured with
`wc -l integrations/scaffold_node/{engine,pin}.mjs` including comments
and blanks. Generated runtime files, captures and tests are separate.

From a development checkout, run native tests offline with
`TRACEBOOK_TEST_SCAFFOLD_NODE=1 python -m pytest tests/test_scaffold_node*.py`.
Set `TRACEBOOK_NODE_TRIAL_MODULES` to the absolute `node_modules` path from
the clean trial installation for the real-engine checks. Set
`TRACEBOOK_NODE_TSC` to an installed TypeScript 5.9.3 compiler for strict
editor contract tests.
