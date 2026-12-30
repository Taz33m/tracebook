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
