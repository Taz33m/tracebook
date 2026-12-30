import { ErrorCodes, OrderBook, Side } from 'nodejs-order-book';
import { applied, rejected } from './reply.mjs';
import { fromNumber, toNumber } from './integer.mjs';

export const identity = { name: 'nodejs-order-book', version: '11.0.0', language: 'TypeScript' };
export const lotPlaces = 6;

function result(id, response, invalid) {
  if (response.err) {
    switch (response.err.code) {
      case ErrorCodes.ORDER_ALREDY_EXISTS: return rejected('DUPLICATE_ORDER_ID');
      case ErrorCodes.ORDER_NOT_FOUND: return rejected('ORDER_NOT_ACTIVE');
      case ErrorCodes.INVALID_PRICE:
      case ErrorCodes.INVALID_QUANTITY:
      case ErrorCodes.INVALID_PRICE_OR_QUANTITY: return rejected(invalid);
      default: throw new Error(response.err.message);
    }
  }
  const fills = [];
  function maker(order, size) {
    // The library also returns the incoming order in done or partial.
    if (order.id === id) return;
    const [buy, sell] = order.side === Side.BUY ? [order.id, id] : [id, order.id];
    fills.push({
      buyId: BigInt(buy), sellId: BigInt(sell),
      ticks: fromNumber(order.price), lots: fromNumber(size),
    });
  }
  for (const order of response.done) maker(order, order.size);
  if (response.partial) maker(response.partial, response.partialQuantityProcessed);
  return applied(...fills);
}

export class Book {
  native = new OrderBook();

  submit(order) {
    const id = String(order.id);
    return result(id, this.native.limit({
      id, accountId: String(order.owner), side: Side[order.side],
      price: toNumber(order.ticks), size: toNumber(order.lots),
    }), 'INVALID_ORDER');
  }

  cancel(id) {
    return this.native.cancel(String(id)) ? applied() : rejected('ORDER_NOT_ACTIVE');
  }

  reduce(id, by) {
    const order = this.native.order(String(id));
    if (!order) return rejected('ORDER_NOT_ACTIVE');
    const left = fromNumber(order.size) - by;
    if (left < 0n) return rejected('INVALID_ORDER');
    if (!left) return this.cancel(id);
    // modify loses priority. Keep that behavior observable.
    return result(order.id, this.native.modify(order.id, { size: toNumber(left) }), 'INVALID_ORDER');
  }

  replace(change) {
    const id = String(change.id);
    const update = {};
    if (change.ticks !== null) update.price = toNumber(change.ticks);
    if (change.lots !== null) update.size = toNumber(change.lots);
    return result(id, this.native.modify(id, update), 'INVALID_REPLACEMENT');
  }

  clear() {
    this.native = new OrderBook();
    return applied();
  }

  snapshot() {
    const { bids, asks } = this.native.snapshot();
    return [...bids, ...asks].flatMap(level => level.orders.map(order => ({
      id: BigInt(order.id), owner: BigInt(order.accountId),
      side: order.side === Side.BUY ? 'BUY' : 'SELL',
      ticks: fromNumber(order.price), lots: fromNumber(order.size),
    })));
  }
}
