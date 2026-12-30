// Keep all JSON integer tokens exact. Price and quantity decimals retain
// their original spelling until the native grid chooses a conversion.
export class DecimalToken {
  constructor(source) { this.source = source; }
}

export class ProtocolError extends Error {}

function fieldCount(line) {
  // JSON.parse validates syntax but collapses duplicate keys before calling
  // the reviver. Count only actual separators, including escaped key aliases.
  let quoted = false, count = 0;
  for (let i = 0; i < line.length; i++) {
    if (quoted && line[i] === '\\') i++;
    else if (line[i] === '"') quoted = !quoted;
    else if (!quoted && line[i] === ':') count++;
  }
  return count;
}

export function decode(line) {
  let visited = 0;
  try {
    const frame = JSON.parse(line, (key, value, context) => {
      if (Array.isArray(value)) throw new ProtocolError('requests cannot contain arrays');
      if (value && typeof value === 'object') visited += Object.keys(value).length;
      if (typeof value !== 'number') return value;
      const token = context?.source;
      if (!token) throw new Error('use Node.js 24+ for lossless JSON');
      if (token.length > 400) throw new ProtocolError('numeric token exceeds 400 characters');
      if (/^-?\d+$/.test(token)) return BigInt(token);
      if (!Number.isFinite(value)) throw new ProtocolError('expected finite number');
      return new DecimalToken(token);
    });
    if (fieldCount(line) !== visited) throw new ProtocolError('duplicate JSON field');
    if (!frame || Object.getPrototypeOf(frame) !== Object.prototype) {
      throw new ProtocolError('expected request object');
    }
    return frame;
  } catch (error) {
    if (error instanceof SyntaxError) throw new ProtocolError(error.message);
    throw error;
  }
}

export function encode(frame) {
  if (!JSON.rawJSON) throw new Error('use Node.js 24+ for lossless JSON');
  return JSON.stringify(frame, (key, value) =>
    typeof value === 'bigint' ? JSON.rawJSON(value.toString()) : value);
}
