pub mod engine;
mod input;
mod output;
mod snapshot;
mod units;

pub use input::{Change, Limit, Side};
pub use output::{Execution, Fill, Reason, Reply};

#[derive(Debug, Clone, Copy)]
pub struct At {
    /// One-based protocol event index, including rejected events.
    pub index: u64,
    pub timestamp_ns: Option<u64>,
}

use engine::Book;
use input::Command;
use std::collections::BTreeMap;
use tracebook_conformance_protocol::{
    BookState, ConfigWire, EngineAdapter, MarketEvent, ObservationFrame,
};
use units::Units;

pub struct Adapter {
    units: Units,
    books: BTreeMap<String, Book>,
}

impl Adapter {
    pub fn new(config: ConfigWire) -> Result<Self, String> {
        Ok(Self {
            units: Units::new(config)?,
            books: BTreeMap::new(),
        })
    }

    fn dispatch(&mut self, symbol: &str, command: Command, at: At) -> Reply {
        use std::collections::btree_map::Entry;
        let mut ephemeral;
        let book = match self.books.entry(symbol.into()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) if matches!(command, Command::Submit(_) | Command::Clear) => {
                entry.insert(Book::open(symbol)?)
            }
            Entry::Vacant(_) => {
                // Exercise the actual inactive-ID path without adding a book
                // to canonical state for an unknown cancel/reduce/replace.
                ephemeral = Book::open(symbol)?;
                &mut ephemeral
            }
        };
        match command {
            Command::Submit(order) => book.submit(order, at),
            Command::Cancel(id) => book.cancel(id, at),
            Command::Reduce { id, by } => book.reduce(id, by, at),
            Command::Replace(change) => book.replace(change, at),
            Command::Clear => book.clear(at),
        }
    }

    fn observe(&mut self, event: &MarketEvent, index: u64) -> Result<ObservationFrame, String> {
        let command = self.units.command(event)?;
        let at = At {
            index,
            timestamp_ns: event.timestamp_ns,
        };
        let result = self.dispatch(&event.symbol, command, at)?;
        let (outcome, trades) = self.units.execution(&event.symbol, result)?;
        let state = self.snapshot()?;
        Ok(ObservationFrame {
            kind: "observation",
            index,
            outcome,
            trades,
            state_hash: state.digest()?,
            resting_order_count: state.order_count(),
        })
    }
}

impl EngineAdapter for Adapter {
    fn apply(&mut self, event: &MarketEvent, index: u64) -> Result<ObservationFrame, String> {
        self.observe(event, index)
            .map_err(|error| format!("event {index} {} {:?}: {error}", event.op, event.symbol))
    }

    fn snapshot(&self) -> Result<BookState, String> {
        let books = self
            .books
            .iter()
            .map(|(symbol, native)| {
                native
                    .snapshot()
                    .and_then(|orders| self.units.book(symbol, orders))
                    .map_err(|error| format!("snapshot {symbol:?}: {error}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(BookState { books })
    }
}
