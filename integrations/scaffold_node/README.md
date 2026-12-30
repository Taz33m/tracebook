# Replay the TypeScript order book trial

From a Tracebook checkout with the CLI installed, create a fresh project
using the [journal](recording/commands.jsonl) and the [hand-written
trace](recording/expected.jsonl). This example fixes the symbol to DEMO,
scales milliseconds to nanoseconds and interprets the native update size
as absolute remaining lots. Inspect the variant comments in the generated
`engine.mjs` before copying in the completed translation.

```sh
example="$PWD/integrations/scaffold_node"
sample="$example/recording"
project="$(mktemp -d)/node-book"
tracebook scaffold node "$project" --from-recording "$sample/commands.jsonl" \
  --reviewed-map "$sample/reviewed.json" --expected "$sample/expected.jsonl"
tracebook record translate "$sample/commands.jsonl" --mapping "$project/mapping.json" \
  --expect-trace sha256:3256341050d7b491c570523af802938cb815b97f8bb31fdb6b0139422ad71f55 \
  --output "$project/native.jsonl"
cp "$example"/package*.json "$example"/*.mjs "$project/"
cd "$project"
npm ci --ignore-scripts --no-audit --no-fund
node capture.mjs > recaptured.jsonl
cmp "$sample/commands.jsonl" recaptured.jsonl
tracebook run native.jsonl --candidate node adapter.mjs
```

The [capture](capture.mjs) sends synthetic orders directly to the library
and prints its journal objects with a controlled clock. The comparison
should find no byte differences and replay should match all five events.
This covers the successful calls in the sample. The journal can omit failed
requests and has no separate reduce instruction.
Use a full request log to test rejection and reduction semantics.

```sh
tracebook doctor . --candidate node adapter.mjs
tracebook doctor . --extended --candidate node adapter.mjs
```

The dependency graph for this optional trial is locked to
[nodejs-order-book 11.0.0](https://www.npmjs.com/package/nodejs-order-book/v/11.0.0)
and its two runtime dependencies. The bare scaffold requires no npm install.

Expect one difference on `reduce` at event 3 in the standard checks.
The extended checks also find `partial-reduce` at event 4. The library's public
`modify` puts the reduced bid behind its peer. This example preserves the
native queue and every maker fill, including the last partially filled maker.
The library accepts source IDs and owners as strings. Price ticks and size
lots go through checked safe integers, with six fractional quantity places.

The direct check `node --test checks.test.mjs` should report only
`reduce priority` as failing. Both `maker sequence` and
`crossing replacement` should pass.

The trial checks the installed dependency tree before importing the book.
Its `revision` is the exact npm release. Its `snapshot_id` covers package
files including both runtime dependencies. The installer's root
`.package-lock.json` cache is excluded. The check detects stale or edited
dependencies in a normal installation. It does not attest to the adapter
hooks, Node installation or runtime environment.

This example accepts positive sizes that are multiples of one millionth
and fit in 9,007,199,254,740,991 lots per order. A more precise input or an
unsafe integer fails the adapter. Neither becomes a rounded order or a
business rejection. The starter itself supports `bigint` native quantities.
