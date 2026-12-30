//! Optional translations for engines with absolute-quantity amendment.
//! These helpers read the engine's full queue. Use native lookup directly
//! if your book is large or exposes different amendment semantics.
use crate::engine::Book;
use crate::{At, Execution, Limit, Reason, Reply};

impl Execution {
    pub fn inactive() -> Self {
        Self::Rejected(Reason::Inactive, "no such resting order".into())
    }
}

fn current(book: &Book, id: u64) -> Result<Option<Limit>, String> {
    let mut orders = book.snapshot()?.into_iter().filter(|order| order.id == id);
    let first = orders.next();
    if orders.next().is_some() {
        return Err(format!("ambiguous native order ID {id}"));
    }
    Ok(first)
}

/// Translate a decrement into an absolute remaining quantity. Delegate a
/// full reduction to native cancel. The amendment must preserve priority.
pub fn reduce_via_amend(
    book: &mut Book,
    id: u64,
    by: u64,
    at: At,
    amend: impl FnOnce(&mut Book, u64) -> Reply,
) -> Reply {
    let Some(order) = current(book, id)? else {
        return Ok(Execution::inactive());
    };
    match order.lots.checked_sub(by) {
        None => Ok(Execution::Rejected(
            Reason::InvalidOrder,
            "exceeds remaining".into(),
        )),
        Some(0) => book.cancel(id, at),
        Some(left) => amend(book, left),
    }
}
