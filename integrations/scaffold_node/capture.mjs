// Generate a reproducible local sample with the library's own journal writer.
// This script runs separately from the adapter. Only its wall clock is fixed.
import './pin.mjs';
const { OrderBook } = await import('nodejs-order-book');
const book = new OrderBook({ enableJournaling: true });
let clock = 1710000000000;
Date.now = () => clock;
const id = '9007199254740993';
for (const send of [
  () => book.limit({ id, side: 'buy', accountId: '9007199254740999', price: 10100, size: 2000000 }),
  () => book.limit({ id: '2', side: 'sell', accountId: '-7', price: 10200, size: 1000000 }),
  () => book.modify(id, { price: 10200 }),
  () => book.modify(id, { size: 500000 }),
  () => book.cancel(id),
]) {
  clock++;
  const reply = send();
  if (!reply?.log || reply.err) throw new Error('missing native journal entry');
  console.log(JSON.stringify(reply.log));
}
