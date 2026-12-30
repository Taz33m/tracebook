import { DecimalToken, ProtocolError } from './wire.mjs';

function token(value, field) {
  if (value instanceof DecimalToken) return value.source;
  if (typeof value === 'bigint' && Number.isFinite(Number(value))) return value.toString();
  throw new ProtocolError(`${field} must be a finite JSON number`);
}

function decimal(units, places) {
  if (!places) return units.toString();
  const digits = units.toString().padStart(places + 1, '0');
  const tail = digits.slice(-places).replace(/0+$/, '');
  return digits.slice(0, -places) + (tail ? '.' + tail : '');
}

function positive(value, field) {
  if (typeof value !== 'bigint' || value <= 0n) throw new Error(`expected positive bigint ${field}`);
}

export class Grid {
  constructor(tick, lotPlaces, outputPlaces) {
    if (typeof tick !== 'string' || tick.length > 400 ||
        !/^(0|[1-9]\d*)(\.\d*[1-9])?$/.test(tick) ||
        !Number.isFinite(Number(tick)) || Number(tick) <= 0) {
      throw new ProtocolError('expected canonical positive decimal tick_size');
    }
    for (const places of [lotPlaces, outputPlaces]) {
      if (!Number.isInteger(places) || places < 0 || places > 18) {
        throw new Error('native and output places must be integers between 0 and 18');
      }
    }
    this.tick = Number(tick);
    this.tickUnits = BigInt(tick.replace('.', ''));
    this.tickPlaces = tick.split('.')[1]?.length ?? 0;
    this.lotPlaces = lotPlaces;
    this.outputPlaces = outputPlaces;
  }

  ticks(value) {
    // Match the host's binary64 division and ties-to-even snapping.
    const target = Number(token(value, 'price')) / this.tick;
    if (target <= 0) return 0n;
    const floor = Math.floor(target);
    const rest = target - floor;
    const count = floor + Number(rest > 0.5 || (rest === 0.5 && floor % 2 === 1));
    if (!Number.isSafeInteger(count)) throw new Error('price exceeds safe tick range');
    return BigInt(count);
  }

  price(ticks) {
    positive(ticks, 'ticks');
    return decimal(ticks * this.tickUnits, this.tickPlaces);
  }
}
