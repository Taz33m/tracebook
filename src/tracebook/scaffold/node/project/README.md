# Connect a JavaScript or TypeScript book

Use Node.js 24 or newer. The starter requires no npm install. Run
`node --check engine.mjs` to check syntax. Edit [engine.mjs](engine.mjs)
and set a real name, version and language in `identity`. The runner creates
one `Book` per symbol. Hooks can return a value or a Promise. TypeScript
implementations can import the [Hooks interface](types.d.ts) as a type.

Return `applied(...fills)` in execution order or `rejected('ORDER_NOT_ACTIVE')`
with the actual rejection code. Throw on an adapter or engine failure.

Run `node --test checks.test.mjs` to exercise the hooks without a host.
On a fresh project, each unbound method should fail by name. Focus on
one with `node --test --test-name-pattern=cancel checks.test.mjs`.

## Choose the native units

Order IDs, owners, event indexes and optional nanosecond timestamps use
`bigint`. Keep IDs in this type or pass them as decimal strings. If the
native API requires JavaScript numbers, use `toNumber` and `fromNumber`
from [integer.mjs](integer.mjs) to reject unsafe integers.

A tick is the negotiated price increment. One lot is 10 to the power
`-lotPlaces` units. Set `lotPlaces` in `engine.mjs` to a value from 0 to 18.
For example, with 6 places a size of 1.5 arrives as `1500000n`. The grid
rejects positive quantities between lots. Reporting precision affects
observations only. Prices snap to the nearest tick with ties to even.

To check the editable JS with an existing TypeScript 5.9 installation, run
`tsc --noEmit --allowJs --checkJs --strict --target ES2022 --module NodeNext engine.mjs integer.mjs`.
The JSDoc `@import` for `./types.js` resolves to `types.d.ts` at type-check
time. There is no runtime import or compile step.

For TypeScript with erasable types only, implement the hooks in a local
`book.mts` and re-export `Book`, `identity` and `lotPlaces` from `engine.mjs`
with `export * from './book.mts';`. Use `import type` for the contracts.
For projects with a build step, import the compiled module instead.
Use `identity.revision` and `identity.snapshot_id` only if you can identify
the actual running sources. A metadata string alone cannot prove that.
