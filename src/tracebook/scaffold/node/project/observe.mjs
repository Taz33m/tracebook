import { createHash } from 'node:crypto';
import { encode } from './wire.mjs';

function orderId(id) {
  if (typeof id !== 'bigint' || id <= 0n) throw new Error('expected positive bigint order ID');
  return id;
}

export function decision(symbol, reply, grid) {
  if (reply?.status === 'rejected') {
    if (typeof reply.reason !== 'string' || !/^[A-Z][A-Z0-9_]*$/.test(reply.reason)) {
      throw new Error('expected uppercase rejection code');
    }
    if (reply.fills !== undefined) throw new Error('rejection cannot contain fills');
    return { outcome: { status: 'rejected', reason: reply.reason, message: null }, trades: [] };
  }
  if (reply?.status !== 'applied' || reply.reason !== undefined || !Array.isArray(reply.fills)) {
    throw new Error('return applied(...fills) or rejected(code) from engine.mjs');
  }
  const trades = [];
  for (const { buyId, sellId, ticks, lots } of reply.fills) {
    trades.push({
      symbol, buy_order_id: orderId(buyId), sell_order_id: orderId(sellId),
      price: grid.price(ticks), quantity: grid.quantity(lots),
    });
  }
  return { outcome: { status: 'applied', reason: null, message: null }, trades };
}

// Construct state objects in sorted key order for the canonical UTF-8 hash.
// Preserve the engine's per-side priority, even when it differs from FIFO.
export function snapshot(symbol, orders, grid) {
  if (!Array.isArray(orders)) throw new Error('snapshot must return an array of orders');
  const ids = new Set();
  const asks = [], bids = [];
  for (const { id, side, ticks, lots, owner } of orders) {
    if (ids.has(id)) throw new Error(`duplicate native order ID ${id}`);
    ids.add(id);
    if (side !== 'BUY' && side !== 'SELL') throw new Error('expected BUY or SELL in snapshot');
    if (typeof owner !== 'bigint') throw new Error('snapshot owner must be bigint');
    (side === 'BUY' ? bids : asks).push({
      order_id: orderId(id), order_type: 'LIMIT', owner,
      price: grid.price(ticks), remaining_quantity: grid.quantity(lots),
    });
  }
  return { asks, bids, symbol };
}

export function state(books) {
  // UTF-8 compares by code point. JS default sort compares UTF-16 code units.
  return { books: books.sort((a, b) => Buffer.compare(Buffer.from(a.symbol), Buffer.from(b.symbol))) };
}

export function summary(state) {
  const count = state.books.reduce((n, book) => n + book.bids.length + book.asks.length, 0);
  return {
    state_hash: createHash('sha256').update(encode(state)).digest('hex'),
    resting_order_count: count,
  };
}
