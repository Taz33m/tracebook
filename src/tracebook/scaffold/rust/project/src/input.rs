//! Typed FIFO inputs. Zero ticks/lots request an invalid order rejection.
//! A missing change field keeps the native order's current value.
use crate::units::Units;
use serde_json::Number;
use tracebook_conformance_protocol::MarketEvent;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limit {
    pub id: u64,
    pub side: Side,
    pub ticks: u64,
    pub lots: u64,
    pub owner: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Change {
    pub id: u64,
    pub ticks: Option<u64>,
    pub lots: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Submit(Limit),
    Cancel(u64),
    Reduce { id: u64, by: u64 },
    Replace(Change),
    Clear,
}

impl Units {
    fn lots(&self, value: &Number) -> Result<u64, String> {
        // Preserve invalid nonpositive requests without clipping a positive
        // quantity outside the supported native precision into range.
        let text = value.to_string();
        let mantissa = text
            .split_once(['e', 'E'])
            .map_or(text.as_str(), |(m, _)| m);
        if text.starts_with('-') || mantissa.bytes().all(|byte| matches!(byte, b'0' | b'.')) {
            return Ok(0);
        }
        self.quantity.units(value)
    }

    pub fn command(&self, event: &MarketEvent) -> Result<Command, String> {
        if event.symbol.trim().is_empty() {
            return Err("symbol is required".into());
        }
        if event.op == "clear" {
            return Ok(Command::Clear);
        }
        let id = event
            .order_id
            .as_ref()
            .and_then(Number::as_u64)
            .filter(|id| *id > 0)
            .ok_or("order_id must be a positive u64")?;
        let price = || {
            event
                .price
                .as_ref()
                .map(|value| self.ticks(value))
                .transpose()
        };
        let quantity = || {
            event
                .quantity
                .as_ref()
                .map(|value| self.lots(value))
                .transpose()
        };
        match event.op.as_str() {
            "new" => {
                if event.order_type != "LIMIT" {
                    return Err(format!("fifo-limit-v1 cannot submit {}", event.order_type));
                }
                let side = match event.side.as_deref() {
                    Some("BUY") => Side::Buy,
                    Some("SELL") => Side::Sell,
                    _ => return Err("side must be BUY or SELL".into()),
                };
                Ok(Command::Submit(Limit {
                    id,
                    side,
                    ticks: price()?.ok_or("price is required")?,
                    lots: quantity()?.ok_or("quantity is required")?,
                    owner: event.owner,
                }))
            }
            "cancel" => Ok(Command::Cancel(id)),
            "reduce" => {
                let by = quantity()?.ok_or("reduction quantity is required")?;
                if by == 0 {
                    return Err("reduction quantity must be positive".into());
                }
                Ok(Command::Reduce { id, by })
            }
            "replace" => {
                if event.price.is_none() && event.quantity.is_none() {
                    return Err("replace requires price or quantity".into());
                }
                Ok(Command::Replace(Change {
                    id,
                    ticks: price()?,
                    lots: quantity()?,
                }))
            }
            op => Err(format!("unsupported operation {op:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracebook_conformance_protocol::ConfigWire;

    fn command(fields: &str) -> Result<Command, String> {
        let units = Units::new(ConfigWire {
            quantity_decimal_places: 0,
            ..ConfigWire::default()
        })?;
        let json = format!(r#"{{"symbol":"A","order_id":18446744073709551615,{fields}}}"#);
        units.command(&serde_json::from_str(&json).unwrap())
    }

    #[test]
    fn preserve_source_fields_and_lot_precision_despite_output_rounding() {
        assert_eq!(
            command(r#""op":"new","side":"SELL","owner":8,"price":1.015,"quantity":2.125"#),
            Ok(Command::Submit(Limit {
                id: u64::MAX,
                side: Side::Sell,
                ticks: 101,
                lots: 2_125_000_000_000,
                owner: 8
            }))
        );
        assert_eq!(
            command(r#""op":"reduce","quantity":1e-12"#),
            Ok(Command::Reduce {
                id: u64::MAX,
                by: 1
            })
        );
        assert_eq!(
            command(r#""op":"replace","quantity":1.04"#),
            Ok(Command::Replace(Change {
                id: u64::MAX,
                ticks: None,
                lots: Some(1_040_000_000_000)
            }))
        );
    }

    #[test]
    fn distinguish_an_invalid_change_from_omitted_fields_and_range_errors() {
        assert_eq!(
            command(r#""op":"replace","price":0.004"#),
            Ok(Command::Replace(Change {
                id: u64::MAX,
                ticks: Some(0),
                lots: None
            }))
        );
        for bad in ["0", "-1", "0.00e+1"] {
            assert_eq!(
                command(&format!(r#""op":"replace","quantity":{bad}"#)),
                Ok(Command::Replace(Change {
                    id: u64::MAX,
                    ticks: None,
                    lots: Some(0)
                }))
            );
        }
        for bad in [
            "1e-13",
            "1e-999",
            "18446744.073709551616",
            "1.0000000000000000001",
        ] {
            assert!(command(&format!(r#""op":"replace","quantity":{bad}"#)).is_err());
        }
    }
}
