# Replay the TypeScript order book trial

Generate a fresh project from a checkout with Tracebook installed.
The next copy replaces only this new project's throw-only hooks.

```sh
tracebook scaffold node /tmp/node-book
cp integrations/scaffold_node/{package.json,package-lock.json,engine.mjs,pin.mjs} /tmp/node-book/
cd /tmp/node-book
npm ci --ignore-scripts --no-audit --no-fund
tracebook doctor . --candidate node adapter.mjs
```

The dependency graph for this optional trial is locked to
[nodejs-order-book 11.0.0](https://www.npmjs.com/package/nodejs-order-book/v/11.0.0)
and its two runtime dependencies. The bare scaffold requires no npm install.

Expect one difference on `reduce` at event 3. The library's public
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
