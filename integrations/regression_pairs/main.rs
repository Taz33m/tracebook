use regression_pair::adapter::FaultMode;
use regression_pair::server::{EngineIdentity, run};

fn main() {
    let identity = EngineIdentity {
        name: "orderbook-rs FIFO adapter",
        version: env!("ENGINE_REVISION"),
    };
    std::process::exit(run(FaultMode::None, identity));
}
