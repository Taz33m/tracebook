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
    if (error instanceof RangeError) throw new ProtocolError('request nesting too deep');
    if (error instanceof SyntaxError) throw new ProtocolError(error.message);
    throw error;
  }
}

export function encode(frame) {
  if (!JSON.rawJSON) throw new Error('use Node.js 24+ for lossless JSON');
  return JSON.stringify(frame, (key, value) =>
    typeof value === 'bigint' ? JSON.rawJSON(value.toString()) : value);
}

const maxBytes = 16 * 1024 * 1024;

export async function* frames(input) {
  const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  let parts = [], bytes = 0;
  function line() {
    try {
      return utf8.decode(Buffer.concat(parts, bytes));
    } catch {
      throw new ProtocolError('invalid UTF-8 frame');
    }
  }
  for await (const chunk of input) {
    let start = 0;
    while (start < chunk.length) {
      const end = chunk.indexOf(10, start);
      const part = chunk.subarray(start, end < 0 ? chunk.length : end);
      bytes += part.length;
      if (bytes > maxBytes) throw new ProtocolError('request exceeds 16 MiB');
      parts.push(part);
      if (end < 0) break;
      yield line();
      parts = [];
      bytes = 0;
      start = end + 1;
    }
  }
  if (bytes) yield line();
}

export async function write(frame) {
  const line = encode(frame);
  if (Buffer.byteLength(line) > maxBytes) throw new Error('response exceeds 16 MiB');
  await new Promise((resolve, reject) => {
    process.stdout.write(line + '\n', error => error ? reject(error) : resolve());
  });
}
