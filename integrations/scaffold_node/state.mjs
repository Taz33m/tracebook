// Read the maker from the native response, single-order lookup and price levels.
import './pin.mjs';
import assert from 'node:assert/strict';
const { OrderBook } = await import('nodejs-order-book');

for (const end of ['fill', 'cancel']) {
  const book = new OrderBook();
  let filled = 0;
  function capture(status, withdrawn = 0) {
    const live = book.order('1');
    // The library removes closed orders. Only the close path identifies the
    // terminal state. The live quantity and snapshot are separate API reads.
    const orderStatus = live
      ? live.size === live.origSize ? 'NEW' : 'PARTIALLY_FILLED'
      : withdrawn ? 'CANCELLED' : 'FILLED';
    const rows = book.snapshot().bids.flatMap(level => level.orders).filter(o => o.id === '1');
    assert.ok(rows.length <= 1);
    console.log(JSON.stringify({
      session: 'node-' + end, symbol: 'X', order_id: '1', status,
      order_status: orderStatus, total: 5, filled, withdrawn,
      remaining: live?.size ?? 0, resting: rows[0]?.size ?? null,
    }));
  }

  function send(id, side, size) {
    const r = book.limit({ id, accountId: id, side, price: 100, size });
    assert.ifError(r.err);
    if (id === '1') {
      assert.equal(r.quantityLeft, size);
      capture('NEW');
      return;
    }
    assert.equal(r.quantityLeft, 0);
    const done = r.done.find(order => order.id === '1');
    assert.ok(Boolean(done) !== Boolean(r.partial?.id === '1'));
    filled += done ? done.size : r.partialQuantityProcessed;
    capture(done ? 'FILLED' : 'PARTIALLY_FILLED');
  }

  send('1', 'buy', 5);
  send('2', 'sell', 2);
  if (end === 'fill') send('3', 'sell', 3);
  else capture('CANCELLED', book.cancel('1').order.size);
}
