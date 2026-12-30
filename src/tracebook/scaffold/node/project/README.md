# Connect a JavaScript or TypeScript book

Use Node.js 24 or newer. The starter needs no npm install.

```sh
node --check engine.mjs
node --test --test-name-pattern=cancel checks.test.mjs
```

Expect the second command to report `engine.mjs: implement cancel`.
Edit [engine.mjs](engine.mjs). Set the name, version and language in
`identity`, create your native book in the constructor and bind `snapshot`
and `submit` first. Try one resting order before adding other operations.

```sh
tracebook run checks/limit.jsonl --candidate node adapter.mjs
```

The runner creates one `Book` per symbol. Hooks can return a value or a
Promise. `at.index` starts at `1n`. `at.timestampNs` is optional data.
Respect file order even if timestamps run backwards.

| Hook | What to return |
| --- | --- |
| `submit` | `applied()` or `applied(...fills)` for acceptance. Include every maker price and both source IDs in execution order. |
| `snapshot` | Array of live limits with original owners and remaining lots in native matching priority for each side. |
| `cancel` | Native decision, such as `rejected('ORDER_NOT_ACTIVE')` for an inactive ID. |
| `reduce` | Remove the given lots. A partial reduction should preserve priority. Check what the engine actually did. |
| `replace` | Apply an absolute remaining size or a new price. Keep fields supplied as `null` unchanged. Include crossing fills. |
| `clear` | Reset this symbol alone and return its outcome. |

For example, one trade at 100 ticks can be reported as
`applied({ buyId: 1n, sellId: 2n, ticks: 100n, lots: 3n })`.
Use `rejected(code)` for an actual rejection. Throw on an adapter failure.
Keep stdout for the protocol. Release resources in the optional `close`.
The runner supports FIFO limit orders with self-trade policy `NONE`.

## Choose native units

Order IDs, owners, event indexes and nanosecond timestamps use `bigint`.
Keep IDs in this type or pass them as decimal strings. For number-based
engines use `toNumber` and `fromNumber` from [integer.mjs](integer.mjs)
to reject unsafe integers.

Prices snap to the nearest tick with ties to even after binary64 division.
Set `lotPlaces` from 0 to 18. With 6 places a size of 1.5 arrives as
`1500000n`. The grid rejects positive quantities between lots. Reporting
precision affects observations only. Zero ticks or lots indicate invalid
inputs on submit or replace. An omitted change uses `null` instead.

## Check the completed adapter

```sh
node --test checks.test.mjs
tracebook doctor . --candidate node adapter.mjs
```

If you generated this project from a recording, see
[GETTING_STARTED.md](GETTING_STARTED.md) for variant indexes and translation
commands. Confirm each field's units before replaying.

## TypeScript

For erasable types, implement and export `Book`, `identity` and `lotPlaces`
in a local `book.mts`. Replace the entire contents of `engine.mjs` with
`export * from './book.mts';`. Appending that line leaves the stub exports
in effect. Use `import type` for the
[contracts](types.d.ts). For projects with a build step, import the
compiled module. The JSDoc import of `./types.js` resolves to `types.d.ts`
during type checking. To check the editable JS with TypeScript 5.9 installed,
run the following command.

```sh
tsc --noEmit --allowJs --checkJs --strict --target ES2022 --module NodeNext engine.mjs integer.mjs
```

Use `identity.revision` and `identity.snapshot_id` only if you can identify
the actual running sources. A metadata string alone cannot prove that.
