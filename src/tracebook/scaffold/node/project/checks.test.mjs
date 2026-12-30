import { deepStrictEqual as expect, ok } from 'node:assert';
import { test } from 'node:test';
import { Book, identity } from './engine.mjs';
import { applied, rejected } from './reply.mjs';

const bid = Object.freeze({ id: 31n, side: 'BUY', ticks: 100n, lots: 4n, owner: -7n });
const inactive = rejected('ORDER_NOT_ACTIVE');

function check(name, run) {
  test(name, async t => {
    const book = new Book('TEST');
    t.after(() => book.close?.());
    let index = 0n;
    await run(book, () => ({ index: ++index, timestampNs: index * 100n }));
  });
}

test('identity', () => {
  ok(identity.name?.trim() && identity.name !== 'unbound', 'set identity.name in engine.mjs');
  ok(identity.version?.trim() && identity.version !== 'development', 'set identity.version in engine.mjs');
});

check('snapshot', async book => {
  expect(await book.snapshot(), []);
});

check('submit', async (book, at) => {
  expect(await book.submit(bid, at()), applied());
  expect(await book.snapshot(), [bid]);
  expect(await book.submit({ ...bid, lots: 2n }, at()), rejected('DUPLICATE_ORDER_ID'));
  expect(await book.submit({ ...bid, id: 32n, ticks: 0n }, at()), rejected('INVALID_ORDER'));
  expect(await book.snapshot(), [bid]);
});

check('cancel', async (book, at) => {
  expect(await book.cancel(bid.id, at()), inactive);
  expect(await book.submit(bid, at()), applied());
  expect(await book.cancel(bid.id, at()), applied());
  expect(await book.cancel(bid.id, at()), inactive);
  expect(await book.snapshot(), []);
});

check('reduce', async (book, at) => {
  expect(await book.reduce(bid.id, 1n, at()), inactive);
  expect(await book.submit(bid, at()), applied());
  expect(await book.reduce(bid.id, 1n, at()), applied());
  expect(await book.reduce(bid.id, 4n, at()), rejected('INVALID_ORDER'));
  expect(await book.snapshot(), [{ ...bid, lots: 3n }]);
  expect(await book.reduce(bid.id, 3n, at()), applied());
  expect(await book.snapshot(), []);
});

check('replace', async (book, at) => {
  const change = { id: bid.id, ticks: null, lots: 5n };
  expect(await book.replace(change, at()), inactive);
  expect(await book.submit(bid, at()), applied());
  for (const [ticks, lots] of [[0n, null], [null, 0n]]) {
    expect(await book.replace({ id: bid.id, ticks, lots }, at()), rejected('INVALID_REPLACEMENT'));
  }
  expect(await book.snapshot(), [bid]);
  expect(await book.replace(change, at()), applied());
  expect(await book.snapshot(), [{ ...bid, lots: 5n }]);
});

check('clear', async (book, at) => {
  expect(await book.clear(at()), applied());
  expect(await book.submit(bid, at()), applied());
  expect(await book.clear(at()), applied());
  expect(await book.snapshot(), []);
});
