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

  lots(value) {
    const raw = token(value, 'quantity');
    if (raw.startsWith('-')) return 0n;
    const [coefficient, exponent = '0'] = raw.split(/[Ee]/);
    const [whole, fraction = ''] = coefficient.split('.');
    const digits = whole + fraction;
    if (BigInt(digits) === 0n) return 0n;
    const shift = this.lotPlaces + Number(exponent) - fraction.length;
    // A positive value below one lot is a translation error. Check before
    // exponentiation, including tokens whose exponent underflows binary64.
    if (shift < -digits.length || (shift < 0 && /[1-9]/.test(digits.slice(shift)))) {
      throw new Error(`quantity ${raw} does not fit ${this.lotPlaces} decimal places`);
    }
    return shift < 0 ? BigInt(digits.slice(0, shift)) : BigInt(digits) * 10n ** BigInt(shift);
  }

  quantity(lots) {
    positive(lots, 'lots');
    if (this.outputPlaces >= this.lotPlaces) return decimal(lots, this.lotPlaces);
    const step = 10n ** BigInt(this.lotPlaces - this.outputPlaces);
    const rest = lots % step;
    let units = lots / step;
    if (rest * 2n > step || (rest * 2n === step && units % 2n === 1n)) units++;
    if (units === 0n) throw new Error('quantity rounds to zero, increase quantity_decimal_places');
    return decimal(units, this.outputPlaces);
  }
}
