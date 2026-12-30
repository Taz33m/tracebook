//! Optional translations for engines with absolute-quantity amendment.
//! These helpers read the engine's full queue. Use native lookup directly
//! if your book is large or exposes different amendment semantics.
use crate::engine::Book;
use crate::{At, Change, Execution, Limit, Reason, Reply};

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

/// Stage both commands on an independent native copy. Never share mutable
/// state, callbacks or network clients between the staged and live engines.
/// Prefer an atomic native replace when the engine exposes one.
pub fn cancel_and_new(
    book: &mut Book,
    change: Change,
    at: At,
    fork: impl FnOnce(&Book) -> Result<Book, String>,
) -> Reply {
    let Some(mut order) = current(book, change.id)? else {
        return Ok(Execution::inactive());
    };
    order.ticks = change.ticks.unwrap_or(order.ticks);
    order.lots = change.lots.unwrap_or(order.lots);
    if order.ticks == 0 || order.lots == 0 {
        return Ok(Execution::Rejected(
            Reason::InvalidReplacement,
            "zero ticks or lots".into(),
        ));
    }
    let mut staged = fork(book)?;
    if staged.snapshot()? != book.snapshot()? {
        return Err("staged book changed order priority or remaining size".into());
    }
    match staged.cancel(order.id, at)? {
        Execution::Applied(fills) if fills.is_empty() => {}
        Execution::Applied(_) => {
            return Err("unexpected fills while cancelling for replacement".into());
        }
        rejected => return Ok(rejected),
    }
    match staged.submit(order, at)? {
        accepted @ Execution::Applied(_) => {
            *book = staged;
            Ok(accepted)
        }
        Execution::Rejected(_, detail) => {
            Ok(Execution::Rejected(Reason::InvalidReplacement, detail))
        }
    }
}
