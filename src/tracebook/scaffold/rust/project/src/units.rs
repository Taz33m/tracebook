//! The wire protocol snaps binary64 prices and submits exact integer lots.
use serde_json::Number;
use tracebook_conformance_protocol::{ConfigWire, QuantityEncoding};

pub struct Units {
    tick: f64,
    coefficient: u64,
    places: usize,
    pub quantity: QuantityEncoding,
}

impl Units {
    pub fn new(config: ConfigWire) -> Result<Self, String> {
        if config.matching_algorithm != "fifo" || config.self_trade_policy != "NONE" {
            return Err(
                "fifo-limit-v1 requires matching_algorithm=fifo and self_trade_policy=NONE".into(),
            );
        }
        let bad_tick = "tick_size must be positive fixed-point text fitting u64 with at most 18 decimal places";
        let text = &config.tick_size;
        let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
        if whole.is_empty()
            || fraction.len() > 18
            || text.ends_with('.')
            || !whole
                .bytes()
                .chain(fraction.bytes())
                .all(|byte| byte.is_ascii_digit())
        {
            return Err(bad_tick.into());
        }
        let coefficient = format!("{whole}{fraction}")
            .parse::<u64>()
            .map_err(|_| bad_tick)?;
        if coefficient == 0 {
            return Err(bad_tick.into());
        }
        Ok(Self {
            tick: text.parse().map_err(|_| bad_tick)?,
            coefficient,
            places: fraction.len(),
            quantity: QuantityEncoding::new(config.quantity_decimal_places)?,
        })
    }

    // A zero result is invalid input for the engine. Preserve it for native
    // rejection, including on replacement where the old order must survive.
    pub fn ticks(&self, price: &Number) -> Result<u64, String> {
        let price = price.as_f64().ok_or("price must be finite")?;
        let ticks = (price.max(0.0) / self.tick).round_ties_even();
        if ticks >= u64::MAX as f64 {
            return Err("price exceeds the u64 tick range".into());
        }
        Ok(ticks as u64)
    }

    pub fn price(&self, ticks: u64) -> Result<String, String> {
        if ticks == 0 {
            return Err("native price must be positive".into());
        }
        // Each operand is u64, so even the largest product fits in u128.
        let value = u128::from(ticks) * u128::from(self.coefficient);
        let scale = 10_u128.pow(self.places as u32);
        let whole = value / scale;
        let fraction = value % scale;
        if fraction == 0 {
            return Ok(whole.to_string());
        }
        Ok(format!("{whole}.{fraction:0width$}", width = self.places)
            .trim_end_matches('0')
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(tick: &str) -> Result<Units, String> {
        Units::new(ConfigWire {
            tick_size: tick.into(),
            ..ConfigWire::default()
        })
    }

    #[test]
    fn snap_like_the_protocol_then_render_exactly() {
        for (tick, price, expected) in [
            ("0.01", "1.015", "1.01"),
            ("0.25", "1.125", "1"),
            ("0.25", "1.375", "1.5"),
            ("0.00125", "0.0025", "0.0025"),
            ("2", "7", "8"),
        ] {
            let units = grid(tick).unwrap();
            let ticks = units.ticks(&price.parse().unwrap()).unwrap();
            assert_eq!(units.price(ticks).unwrap(), expected);
        }
    }

    #[test]
    fn cannot_saturate_or_round_invalid_prices_into_range() {
        for tick in [
            "0",
            "NaN",
            "-2",
            "0.",
            ".1",
            "0.0000000000000000001",
            "18446744073709551616",
        ] {
            assert!(grid(tick).is_err(), "{tick}");
        }
        let units = grid("1").unwrap();
        assert_eq!(units.ticks(&"0.5".parse().unwrap()), Ok(0));
        assert!(units.price(0).is_err());
        assert!(
            units
                .ticks(&"18446744073709551616".parse().unwrap())
                .is_err()
        );
        assert!(units.ticks(&"1e400".parse().unwrap()).is_err());
        let units = grid("0.000000000000000001").unwrap();
        assert_eq!(units.price(u64::MAX).unwrap(), "18.446744073709551615");
    }
}
