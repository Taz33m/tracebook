//! Native results use source IDs and execution order. The server handles JSON.
use crate::units::Units;
use tracebook_conformance_protocol::{Outcome, TradeFill};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Inactive,
    Duplicate,
    InvalidOrder,
    InvalidReplacement,
    InvalidCancel,
}

impl Reason {
    fn code(self) -> &'static str {
        match self {
            Self::Inactive => "ORDER_NOT_ACTIVE",
            Self::Duplicate => "DUPLICATE_ORDER_ID",
            Self::InvalidOrder => "INVALID_ORDER",
            Self::InvalidReplacement => "INVALID_REPLACEMENT",
            Self::InvalidCancel => "INVALID_CANCEL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fill {
    pub buy_id: u64,
    pub sell_id: u64,
    pub ticks: u64,
    pub lots: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Execution {
    Applied(Vec<Fill>),
    Rejected(Reason, String),
}

/// An engine's semantic rejection is a successful translation. Return Err
/// when a native call fails or the result cannot be represented faithfully.
pub type Reply = Result<Execution, String>;

impl Units {
    pub fn execution(
        &self,
        symbol: &str,
        result: Execution,
    ) -> Result<(Outcome, Vec<TradeFill>), String> {
        match result {
            Execution::Rejected(reason, message) => {
                Ok((Outcome::rejected(reason.code(), message), Vec::new()))
            }
            Execution::Applied(fills) => {
                let trades = fills
                    .into_iter()
                    .enumerate()
                    .map(|(i, fill)| {
                        self.trade(symbol, fill)
                            .map_err(|error| format!("fill[{i}]: {error}"))
                    })
                    .collect::<Result<_, _>>()?;
                Ok((Outcome::applied(), trades))
            }
        }
    }

    fn trade(&self, symbol: &str, fill: Fill) -> Result<TradeFill, String> {
        if fill.buy_id == 0 || fill.sell_id == 0 {
            return Err("expected positive source order IDs".into());
        }
        Ok(TradeFill {
            symbol: symbol.into(),
            buy_order_id: fill.buy_id,
            sell_order_id: fill.sell_id,
            price: self.price(fill.ticks)?,
            quantity: self.quantity.format(fill.lots)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILL: Fill = Fill {
        buy_id: 42,
        sell_id: 7,
        ticks: 125,
        lots: 500_000_000_000,
    };

    #[test]
    fn retain_execution_order_and_source_ids() {
        let units = Units::new(Default::default()).unwrap();
        let fills = vec![FILL, Fill { sell_id: 1, ..FILL }];
        let (outcome, trades) = units.execution("ABC", Execution::Applied(fills)).unwrap();
        assert_eq!(outcome.status, "applied");
        assert_eq!(trades.len(), 2);
        assert_eq!(trades[0].symbol, "ABC");
        assert_eq!(trades[0].buy_order_id, 42);
        assert_eq!(trades[0].sell_order_id, 7);
        assert_eq!(trades[1].sell_order_id, 1);
        assert_eq!(trades[0].price, "1.25");
        assert_eq!(trades[0].quantity, "0.5");
    }

    #[test]
    fn malformed_trades_are_operational_failures_even_after_valid_trades() {
        let units = Units::new(Default::default()).unwrap();
        for bad in [
            Fill { buy_id: 0, ..FILL },
            Fill { sell_id: 0, ..FILL },
            Fill { ticks: 0, ..FILL },
            Fill { lots: 0, ..FILL },
        ] {
            let error = units
                .execution("ABC", Execution::Applied(vec![FILL, bad]))
                .unwrap_err();
            assert!(error.contains("fill[1]"), "{error}");
        }
    }

    #[test]
    fn native_rejection_preserves_its_message_and_has_no_fills() {
        let units = Units::new(Default::default()).unwrap();
        let rejected = Execution::Rejected(Reason::Inactive, "book is empty".into());
        let (outcome, trades) = units.execution("ABC", rejected).unwrap();
        assert_eq!(outcome.status, "rejected");
        assert_eq!(outcome.reason, Some("ORDER_NOT_ACTIVE"));
        assert_eq!(outcome.message.as_deref(), Some("book is empty"));
        assert!(trades.is_empty());
    }
}
