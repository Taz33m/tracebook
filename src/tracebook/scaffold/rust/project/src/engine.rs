//! Replace these methods with calls to your native engine. Keep all logging on stderr.
use crate::{At, Change, Limit, Reply};

pub const NAME: &str = "unfinished-engine";
pub const VERSION: &str = "unknown";

pub struct Book {
    // One native order book per symbol, plus any source ID or owner mappings.
}

impl Book {
    pub fn open(_symbol: &str) -> Result<Self, String> {
        Ok(Self {})
    }

    // Preserve fill order. Zero ticks or lots request an invalid order rejection.
    pub fn submit(&mut self, _order: Limit, _at: At) -> Reply {
        Err(
            "implement Book::submit in src/engine.rs to submit a native limit and return fills"
                .into(),
        )
    }

    pub fn cancel(&mut self, _id: u64, _at: At) -> Reply {
        Err("implement Book::cancel in src/engine.rs to cancel by source ID".into())
    }

    // 'by' is a decrement in lots. A partial reduction retains priority.
    // Engines with absolute amendments can opt into lifecycle::reduce_via_amend.
    pub fn reduce(&mut self, _id: u64, _by: u64, _at: At) -> Reply {
        Err("implement Book::reduce in src/engine.rs to reduce or remove a resting order".into())
    }

    // Keep omitted fields. Validate before cancel-and-new under the same ID.
    // See lifecycle::cancel_and_new if these are your native operations.
    pub fn replace(&mut self, _change: Change, _at: At) -> Reply {
        Err("implement Book::replace in src/engine.rs to replace an order and return fills".into())
    }

    pub fn clear(&mut self, _at: At) -> Reply {
        Err("implement Book::clear in src/engine.rs to clear this symbol".into())
    }

    // Read native state in execution order within each price level.
    pub fn snapshot(&self) -> Result<Vec<Limit>, String> {
        Err(
            "implement Book::snapshot in src/engine.rs to return every remaining native order"
                .into(),
        )
    }
}
