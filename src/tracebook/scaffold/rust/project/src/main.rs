use tracebook_conformance_protocol as wire;

struct Adapter;

impl wire::EngineAdapter for Adapter {
    fn apply(&mut self, _: &wire::MarketEvent, _: u64) -> Result<wire::ObservationFrame, String> {
        Err("connect the native engine before applying events".into())
    }

    fn snapshot(&self) -> Result<wire::BookState, String> {
        Err("connect the native engine before reading state".into())
    }
}

fn main() {
    let identity = wire::EngineIdentity {
        name: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
    };
    std::process::exit(wire::run(identity, |_| Ok(Adapter)));
}
