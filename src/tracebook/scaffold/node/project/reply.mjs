/** @import { Fill, Reply } from './types.d.ts' */

/** @param {...Fill} fills @returns {Reply} */
export function applied(...fills) {
  return { status: 'applied', fills };
}

/** @param {string} reason @returns {Reply} */
export function rejected(reason) {
  return { status: 'rejected', reason };
}
