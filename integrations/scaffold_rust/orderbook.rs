//! FIFO trial for orderbook-rs 0.12.0 and pricelevel 0.9.1.
use crate::{At, Change, Execution, Fill, Limit, Reason, Reply, Side};
use orderbook_rs::{OrderBook, OrderBookError, StubClock};
use pricelevel::{Hash32, Id, OrderType, OrderUpdate, Quantity, Side as NativeSide, TimeInForce};
use std::sync::Arc;

pub const NAME: &str = "orderbook-rs (scaffold trial)";
pub const VERSION: &str = "0.12.0";

pub struct Book(OrderBook<()>);

fn source(id: Id) -> Result<u64, String> {
    id.as_u64()
        .ok_or_else(|| "expected sequential source ID".into())
}

fn ticks(raw: u128) -> Result<u64, String> {
    raw.try_into()
        .map_err(|_| "native price exceeds u64".into())
}

fn inactive() -> Execution {
    Execution::Rejected(Reason::Inactive, "no such resting order".into())
}

fn resting(order: &OrderType<()>) -> Result<Limit, String> {
    let user = order.user_id();
    Ok(Limit {
        id: source(order.id())?,
        side: match order.side() {
            NativeSide::Buy => Side::Buy,
            NativeSide::Sell => Side::Sell,
        },
        ticks: ticks(order.price().as_u128())?,
        lots: order.visible_quantity().as_u64(),
        owner: i64::from_be_bytes(user.as_bytes()[24..].try_into().unwrap()),
    })
}

impl Book {
    pub fn open(symbol: &str) -> Result<Self, String> {
        let mut native = OrderBook::with_clock(symbol, Arc::new(StubClock::new()));
        native.set_tick_size(1);
        Ok(Self(native))
    }

    pub fn submit(&mut self, order: Limit, _at: At) -> Reply {
        // Zero is the scaffold's sentinel for invalid wire input. This pin
        // accepts a native zero price, so validate before creating the order.
        if order.ticks == 0 || order.lots == 0 {
            let reason = if self.0.get_order(Id::sequential(order.id)).is_some() {
                Reason::Duplicate
            } else {
                Reason::InvalidOrder
            };
            return Ok(Execution::Rejected(reason, "invalid wire order".into()));
        }
        let side = match order.side {
            Side::Buy => NativeSide::Buy,
            Side::Sell => NativeSide::Sell,
        };
        let mut user = Hash32::zero();
        user.as_bytes_mut()[24..].copy_from_slice(&order.owner.to_be_bytes());
        let result = self.0.add_limit_order_with_user_and_result(
            Id::sequential(order.id),
            order.ticks.into(),
            order.lots,
            side,
            TimeInForce::Gtc,
            user,
            None,
        );
        let trades = match result {
            Ok((_, trades)) => trades,
            Err(error) => {
                let code = match error {
                    OrderBookError::DuplicateOrderId { .. } => Reason::Duplicate,
                    _ => Reason::InvalidOrder,
                };
                return Ok(Execution::Rejected(code, error.to_string()));
            }
        };
        let mut fills = vec![];
        if let Some(result) = trades {
            for fill in result.match_result.trades().as_vec() {
                let maker = source(fill.maker_order_id())?;
                let taker = source(fill.taker_order_id())?;
                let (buy_id, sell_id) = match fill.taker_side() {
                    NativeSide::Buy => (taker, maker),
                    NativeSide::Sell => (maker, taker),
                };
                fills.push(Fill {
                    buy_id,
                    sell_id,
                    ticks: ticks(fill.price().as_u128())?,
                    lots: fill.quantity().as_u64(),
                });
            }
        }
        Ok(Execution::Applied(fills))
    }

    pub fn cancel(&mut self, id: u64, _at: At) -> Reply {
        match self.0.cancel_order(Id::sequential(id)) {
            Ok(Some(_)) => Ok(Execution::Applied(vec![])),
            Ok(None) => Ok(inactive()),
            Err(error) => Err(error.to_string()),
        }
    }

    pub fn reduce(&mut self, id: u64, by: u64, at: At) -> Reply {
        let Some(order) = self.0.get_order(Id::sequential(id)) else {
            return Ok(inactive());
        };
        let Some(left) = order.visible_quantity().as_u64().checked_sub(by) else {
            return Ok(Execution::Rejected(
                Reason::InvalidOrder,
                "exceeds remaining".into(),
            ));
        };
        if left == 0 {
            return self.cancel(id, at);
        }
        let update = OrderUpdate::UpdateQuantity {
            order_id: order.id(),
            new_quantity: Quantity::new(left),
        };
        match self.0.update_order(update) {
            Ok(Some(_)) => Ok(Execution::Applied(vec![])),
            Ok(None) => Ok(inactive()),
            Err(error) => Err(error.to_string()),
        }
    }

    pub fn replace(&mut self, change: Change, at: At) -> Reply {
        let Some(order) = self.0.get_order(Id::sequential(change.id)) else {
            return Ok(inactive());
        };
        let mut old = resting(&order)?;
        old.ticks = change.ticks.unwrap_or(old.ticks);
        old.lots = change.lots.unwrap_or(old.lots);
        if old.ticks == 0 || old.lots == 0 {
            return Ok(Execution::Rejected(
                Reason::InvalidReplacement,
                "zero ticks or lots".into(),
            ));
        }
        match self.cancel(old.id, at)? {
            Execution::Applied(_) => self.submit(old, at),
            other => Ok(other),
        }
    }

    pub fn clear(&mut self, _at: At) -> Reply {
        *self = Self::open(self.0.symbol())?;
        Ok(Execution::Applied(vec![]))
    }

    pub fn snapshot(&self) -> Result<Vec<Limit>, String> {
        let state = self.0.create_snapshot(usize::MAX);
        state
            .bids
            .iter()
            .chain(&state.asks)
            .flat_map(|level| level.orders())
            .map(|order| resting(order))
            .collect()
    }
}

#[cfg(test)]
#[test]
fn native_zero_price_is_accepted_before_wire_validation() {
    let book = Book::open("RAW").unwrap();
    let submitted = book.0.add_limit_order_with_user_and_result(
        Id::sequential(1),
        0,
        1,
        NativeSide::Buy,
        TimeInForce::Gtc,
        Hash32::zero(),
        None,
    );
    assert!(submitted.is_ok());
}
