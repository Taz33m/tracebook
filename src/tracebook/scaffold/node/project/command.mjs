import { DecimalToken, ProtocolError } from './wire.mjs';

export function command(event, index, grid) {
  const {
    op, symbol, order_id: id, side, price, quantity, owner = -1n,
    timestamp_ns: timestampNs = null, order_type: kind = 'LIMIT',
  } = event ?? {};
  if (typeof symbol !== 'string' || !symbol || !symbol.isWellFormed() || symbol !== symbol.trim()) {
    throw new ProtocolError('expected a nonempty normalized symbol');
  }
  if (timestampNs !== null && (typeof timestampNs !== 'bigint' || timestampNs < 0n)) {
    throw new ProtocolError('timestamp_ns must be a nonnegative integer');
  }
  if (typeof owner !== 'bigint') throw new ProtocolError('owner must be an integer');
  if (op !== 'clear' && (typeof id !== 'bigint' || id <= 0n)) {
    throw new ProtocolError('order_id must be a positive integer');
  }
  for (const amount of [price, quantity]) {
    if (amount != null && typeof amount !== 'bigint' && !(amount instanceof DecimalToken)) {
      throw new ProtocolError('expected numeric price and quantity');
    }
  }

  const at = { index, timestampNs };
  switch (op) {
    case 'new': {
      if (kind !== 'LIMIT') throw new Error('this adapter supports LIMIT orders only');
      if (side !== 'BUY' && side !== 'SELL') throw new ProtocolError('expected BUY or SELL');
      const order = { id, side, owner, ticks: grid.ticks(price), lots: grid.lots(quantity) };
      return book => book.submit(order, at);
    }
    case 'reduce': {
      const by = grid.lots(quantity);
      if (!by) throw new ProtocolError('reduce requires a positive quantity');
      return book => book.reduce(id, by, at);
    }
    case 'replace': {
      if (price == null && quantity == null) throw new ProtocolError('empty replacement');
      const change = {
        id,
        ticks: price == null ? null : grid.ticks(price),
        lots: quantity == null ? null : grid.lots(quantity),
      };
      return book => book.replace(change, at);
    }
    case 'cancel': return book => book.cancel(id, at);
    case 'clear': return book => book.clear(at);
    default: throw new ProtocolError('unsupported event operation');
  }
}
