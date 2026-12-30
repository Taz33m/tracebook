use tracebook_adapter::{Adapter, engine};
use tracebook_conformance_protocol::{EngineIdentity, run};

fn main() {
    let identity = EngineIdentity {
        name: engine::NAME,
        version: engine::VERSION,
    };
    std::process::exit(run(identity, Adapter::new));
}
