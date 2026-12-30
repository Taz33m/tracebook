// Use these only when the native API requires JS numbers. Prefer decimal
// strings for external IDs whenever the engine accepts them.

/** @param {bigint} value @returns {number} */
export function toNumber(value) {
  if (typeof value !== 'bigint') throw new TypeError('expected bigint');
  const number = Number(value);
  if (!Number.isSafeInteger(number)) throw new RangeError(`${value} exceeds safe integer range`);
  return number;
}

/** @param {number} value @returns {bigint} */
export function fromNumber(value) {
  if (!Number.isSafeInteger(value)) throw new RangeError(`${value} is not a safe integer`);
  return BigInt(value);
}
