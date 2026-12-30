pub mod engine;
mod input;
mod output;
mod snapshot;
pub mod units;

pub use input::{Change, Limit, Side};
pub use output::{Execution, Fill, Reason, Reply};

#[derive(Debug, Clone, Copy)]
pub struct At {
    /// One-based protocol event index, including rejected events.
    pub index: u64,
    pub timestamp_ns: Option<u64>,
}
