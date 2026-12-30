# Connect a JavaScript or TypeScript book

Use Node.js 24 or newer. The starter requires no npm install. Run
`node --check engine.mjs` to check syntax. Edit [engine.mjs](engine.mjs)
and set a real name, version and language in `identity`. The runner creates
one `Book` per symbol. Hooks can return a value or a Promise. TypeScript
implementations can import the [Hooks interface](types.d.ts) as a type.

Return `applied(...fills)` in execution order or `rejected('ORDER_NOT_ACTIVE')`
with the actual rejection code. Throw on an adapter or engine failure.
