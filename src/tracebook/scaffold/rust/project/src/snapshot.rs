//! Canonicalize levels, never reconstruct FIFO order from IDs or input events.
use crate::input::{Limit, Side};
use crate::units::Units;
use std::cmp::Reverse;
use std::collections::BTreeSet;
use tracebook_conformance_protocol::{BookSnapshot, RestingOrder};

impl Units {
    pub fn book(&self, symbol: &str, orders: Vec<Limit>) -> Result<BookSnapshot, String> {
        let mut seen = BTreeSet::new();
        for order in &orders {
            if order.id == 0 || !seen.insert(order.id) {
                return Err(format!("invalid or repeated resting order ID {}", order.id));
            }
        }
        let (mut bids, mut asks): (Vec<_>, Vec<_>) = orders
            .into_iter()
            .partition(|order| order.side == Side::Buy);
        // Stable sort preserves the engine's queue within each price.
        bids.sort_by_key(|order| Reverse(order.ticks));
        asks.sort_by_key(|order| order.ticks);
        Ok(BookSnapshot {
            symbol: symbol.into(),
            bids: self.queue(bids)?,
            asks: self.queue(asks)?,
        })
    }

    fn queue(&self, orders: Vec<Limit>) -> Result<Vec<RestingOrder>, String> {
        orders
            .into_iter()
            .map(|order| {
                let context = |error| format!("resting order {}: {error}", order.id);
                Ok(RestingOrder {
                    order_id: order.id,
                    price: self.price(order.ticks).map_err(context)?,
                    remaining_quantity: self.quantity.format(order.lots).map_err(context)?,
                    owner: order.owner,
                    order_type: "LIMIT",
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracebook_conformance_protocol::{BookState, ConfigWire};

    fn order(id: u64, side: Side, ticks: u64) -> Limit {
        Limit {
            id,
            side,
            ticks,
            lots: 2_000_000_000_000,
            owner: 7,
        }
    }

    #[test]
    fn published_single_order_hash() {
        let units = Units::new(Default::default()).unwrap();
        let book = units
            .book("TEST", vec![order(10, Side::Buy, 10_000)])
            .unwrap();
        let state = BookState { books: vec![book] };
        assert_eq!(
            state.digest().unwrap(),
            "18de97d9cb98a7ca4dbc2215a748f7fded7607f05782a33338fcc6f6f0b91c62"
        );
    }

    #[test]
    fn canonicalize_prices_while_preserving_fifo_on_both_sides() {
        let units = Units::new(Default::default()).unwrap();
        let book = units
            .book(
                "X",
                vec![
                    order(4, Side::Buy, 100),
                    order(5, Side::Sell, 102),
                    order(2, Side::Buy, 100),
                    order(6, Side::Buy, 101),
                    order(3, Side::Sell, 102),
                    order(1, Side::Sell, 104),
                ],
            )
            .unwrap();
        let ids = |queue: &[RestingOrder]| queue.iter().map(|o| o.order_id).collect::<Vec<_>>();
        assert_eq!(ids(&book.bids), [6, 4, 2]);
        assert_eq!(ids(&book.asks), [5, 3, 1]);
    }

    #[test]
    fn report_bad_ids_and_unrepresentable_remainders_instead_of_dropping_orders() {
        let units = Units::new(ConfigWire {
            quantity_decimal_places: 0,
            ..ConfigWire::default()
        })
        .unwrap();
        let first = order(8, Side::Buy, 110);
        let second = order(8, Side::Sell, 111);
        assert!(
            units
                .book("X", vec![first, second])
                .unwrap_err()
                .contains("ID 8")
        );
        assert!(units.book("X", vec![Limit { id: 0, ..first }]).is_err());
        let error = units
            .book("X", vec![Limit { lots: 1, ..first }])
            .unwrap_err();
        assert!(error.contains("order 8") && error.contains("quantity_decimal_places=0"));
    }
}
