//! Native smoke fixture for the generated crate, pinned by gocronx_matcher.
use crate::{At, Change, Execution, Fill, Limit, Reason, Reply, Side};
use matcher::{BookEvent, Order, OrderBook, Quantity, RejectReason};
use std::collections::{BTreeMap, BTreeSet};

pub const NAME: &str = "gocronx/matcher (scaffold trial)";
pub const VERSION: &str = "b8d48356c8a2";

#[derive(Default)]
pub struct Book {
    native: OrderBook,
    owners: BTreeMap<u64, i64>,
}

fn inactive() -> Execution {
    Execution::Rejected(Reason::Inactive, "no such resting order".into())
}

impl Book {
    pub fn open(_symbol: &str) -> Result<Self, String> {
        Ok(Self::default())
    }

    pub fn submit(&mut self, order: Limit, at: At) -> Reply {
        let side = match order.side {
            Side::Buy => matcher::Side::Buy,
            Side::Sell => matcher::Side::Sell,
        };
        let incoming = Order::limit(order.id, side, order.ticks, order.lots);
        let mut fills = Vec::new();
        for event in self
            .native
            .submit_events(incoming, at.timestamp_ns.unwrap_or(at.index))
        {
            match event {
                BookEvent::Rejected { reason, .. } => {
                    let code = match reason {
                        RejectReason::DuplicateOrderId => Reason::Duplicate,
                        _ => Reason::InvalidOrder,
                    };
                    return Ok(Execution::Rejected(code, format!("{reason:?}")));
                }
                BookEvent::Trade(trade) => fills.push(Fill {
                    buy_id: trade.buy_id.get(),
                    sell_id: trade.sell_id.get(),
                    ticks: trade.price.get(),
                    lots: trade.quantity.get(),
                }),
                BookEvent::Rested { order_id, .. } if order_id.get() == order.id => {
                    self.owners.insert(order.id, order.owner);
                }
                _ => {}
            }
        }
        if !fills.is_empty() {
            let active: BTreeSet<_> = self.snapshot()?.into_iter().map(|o| o.id).collect();
            self.owners.retain(|id, _| active.contains(id));
        }
        Ok(Execution::Applied(fills))
    }

    pub fn cancel(&mut self, id: u64, _at: At) -> Reply {
        if !self.native.cancel(id) {
            return Ok(inactive());
        }
        self.owners.remove(&id);
        Ok(Execution::Applied(vec![]))
    }

    fn find(&self, id: u64) -> Result<Option<Limit>, String> {
        Ok(self.snapshot()?.into_iter().find(|o| o.id == id))
    }

    pub fn reduce(&mut self, id: u64, by: u64, at: At) -> Reply {
        let Some(order) = self.find(id)? else {
            return Ok(inactive());
        };
        let Some(left) = order.lots.checked_sub(by) else {
            return Ok(Execution::Rejected(
                Reason::InvalidOrder,
                "exceeds remaining".into(),
            ));
        };
        if left == 0 {
            return self.cancel(id, at);
        }
        let events = self.native.amend(id, None, Some(Quantity(left)));
        match events.as_slice() {
            [BookEvent::Amended { .. }] => Ok(Execution::Applied(vec![])),
            other => Err(format!("unexpected amend result {other:?}")),
        }
    }

    pub fn replace(&mut self, change: Change, at: At) -> Reply {
        let Some(mut old) = self.find(change.id)? else {
            return Ok(inactive());
        };
        old.ticks = change.ticks.unwrap_or(old.ticks);
        old.lots = change.lots.unwrap_or(old.lots);
        if old.ticks == 0 || old.lots == 0 {
            return Ok(Execution::Rejected(
                Reason::InvalidReplacement,
                "zero ticks or lots".into(),
            ));
        }
        if !self.native.cancel(old.id) {
            return Err("lost order before replacement".into());
        }
        self.owners.remove(&old.id);
        self.submit(old, at)
    }

    pub fn clear(&mut self, _at: At) -> Reply {
        *self = Self::default();
        Ok(Execution::Applied(vec![]))
    }

    pub fn snapshot(&self) -> Result<Vec<Limit>, String> {
        // matcher src/book/snapshot.rs v1. Limit records are 49 bytes.
        let bytes = self.native.snapshot();
        let (header, data) = bytes.split_at_checked(20).ok_or("truncated snapshot")?;
        let rows = data.chunks_exact(49);
        if !header.starts_with(b"MATCHER\x01\x00\x00\x00\x01")
            || !rows.remainder().is_empty()
            || header[12..] != (rows.len() as u64).to_be_bytes()
        {
            return Err("unexpected matcher snapshot layout".into());
        }
        rows.map(|row| {
            let number =
                |offset: usize| u64::from_be_bytes(row[offset..offset + 8].try_into().unwrap());
            if row[1] != 2 || number(40) != 0 || row[48] != 0 {
                return Err("expected a visible limit order".into());
            }
            let id = number(8);
            Ok(Limit {
                id,
                side: match row[0] {
                    1 => Side::Buy,
                    2 => Side::Sell,
                    _ => return Err("unexpected native side".into()),
                },
                ticks: number(16),
                lots: number(24).checked_sub(number(32)).ok_or("invalid fill")?,
                owner: *self.owners.get(&id).ok_or("missing source owner")?,
            })
        })
        .collect()
    }
}
