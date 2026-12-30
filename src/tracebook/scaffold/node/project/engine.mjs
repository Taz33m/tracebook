// @ts-check
/** @import { At, Change, Hooks, Limit, Result } from './types.d.ts' */
import { applied, rejected } from './reply.mjs';

export const identity = { name: 'unbound', version: 'development', language: 'JavaScript' };
export const lotPlaces = 12;

/** @implements {Hooks} */
export class Book {
  /** @param {string} symbol */
  constructor(symbol) {
    this.symbol = symbol;
  }

  /** @param {Limit} order @param {At} at @returns {Result} */
  submit(order, at) {
    throw new Error('engine.mjs: implement submit with owner, price ticks and quantity lots');
  }

  /** @param {bigint} id @param {At} at @returns {Result} */
  cancel(id, at) {
    throw new Error('engine.mjs: implement cancel and map inactive IDs');
  }

  /** @param {bigint} id @param {bigint} by @param {At} at @returns {Result} */
  reduce(id, by, at) {
    throw new Error('engine.mjs: implement reduce by a decrement, preserving priority');
  }

  /** @param {Change} change @param {At} at @returns {Result} */
  replace(change, at) {
    throw new Error('engine.mjs: implement replace with absolute size and nullable fields');
  }

  /** @param {At} at @returns {Result} */
  clear(at) {
    throw new Error('engine.mjs: implement clear for this symbol');
  }

  /** @returns {Result<Limit[]>} */
  snapshot() {
    throw new Error('engine.mjs: implement snapshot in native matching priority');
  }

  /** @returns {Result<void>} */
  close() {
    // Release resources here if needed.
  }
}
