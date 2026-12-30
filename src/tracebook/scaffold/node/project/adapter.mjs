import { Console } from 'node:console';
import { Grid } from './grid.mjs';
import { Session } from './session.mjs';
import { decode, frames, ProtocolError, write } from './wire.mjs';

const protocol = 'tracebook.conformance';
const protocol_version = 1n;
globalThis.console = new Console(process.stderr);

async function open(hello) {
  if (hello.type !== 'hello' || hello.protocol !== protocol ||
      hello.protocol_version !== protocol_version) {
    throw new ProtocolError('expected tracebook.conformance hello protocol_version 1');
  }
  const { config = {} } = hello;
  if (!config || Object.getPrototypeOf(config) !== Object.prototype) {
    throw new ProtocolError('expected config object');
  }
  const {
    matching_algorithm = 'fifo', self_trade_policy = 'NONE',
    tick_size = '0.01', quantity_decimal_places = 12n,
  } = config;
  if (matching_algorithm !== 'fifo' || self_trade_policy !== 'NONE') {
    throw new Error('this adapter requires FIFO and self_trade_policy=NONE');
  }
  if (typeof quantity_decimal_places !== 'bigint' ||
      quantity_decimal_places < 0n || quantity_decimal_places > 18n) {
    throw new ProtocolError('quantity_decimal_places must be an integer from 0 through 18');
  }
  const { Book, identity, lotPlaces } = await import('./engine.mjs');
  const grid = new Grid(tick_size, lotPlaces, Number(quantity_decimal_places));
  const engine = {};
  for (const field of ['name', 'version', 'language', 'revision', 'snapshot_id']) {
    const value = identity[field];
    if (value == null && (field === 'revision' || field === 'snapshot_id')) continue;
    if (typeof value !== 'string' || !value.trim()) throw new Error(`invalid identity.${field}`);
    engine[field] = value.trim();
  }
  await write({ type: 'ready', protocol, protocol_version, engine });
  return new Session(Book, grid);
}

async function serve() {
  let session, last = 0n;
  try {
    for await (const line of frames(process.stdin)) {
      if (session && !line.trim()) continue;
      const request = decode(line);
      if (!session) {
        session = await open(request);
        continue;
      }
      const { type, index, event } = request;
      if (type === 'event') {
        if (index !== last + 1n) throw new ProtocolError(`expected event index ${last + 1n}`);
        try {
          await write(await session.apply(event, index));
        } catch (error) {
          if (error instanceof ProtocolError) throw error;
          throw new Error(`event ${index} ${event.op} ${event.symbol}: ${error}`);
        }
        last = index;
      } else if (type === 'snapshot') {
        if (index !== last) throw new ProtocolError(`expected snapshot index ${last}`);
        await write({ type: 'snapshot', index, state: await session.read() });
      } else if (type === 'finish') {
        if (request.event_count !== last) throw new ProtocolError(`expected event_count ${last}`);
        await session.close();
        return await write({ type: 'complete', event_count: last });
      } else {
        throw new ProtocolError('expected event, snapshot or finish');
      }
    }
    throw new ProtocolError('input ended before finish');
  } finally {
    try {
      await session?.close();
    } catch (error) {
      console.error(error);
    }
  }
}

try {
  if (Number(process.versions.node.split('.')[0]) < 24) throw new Error('use Node.js 24+');
  await serve();
} catch (error) {
  const code = error instanceof ProtocolError ? 'PROTOCOL_ERROR' : 'ADAPTER_ERROR';
  process.stdout.write(JSON.stringify({ type: 'error', code, message: String(error).slice(0, 4096) }) + '\n');
  process.exitCode = 2;
}
