use tracebook_adapter::{Adapter, engine};
use tracebook_conformance_protocol::{EngineIdentity, SourceIdentity, run_with_source};

fn main() {
    let identity = EngineIdentity {
        name: engine::NAME,
        version: engine::VERSION,
    };
    // Cargo tracks option_env! inputs when recompiling. A running binary
    // cannot be relabeled with its caller's environment or hello message.
    let source = SourceIdentity::from_options(
        option_env!("TRACEBOOK_CANDIDATE_REVISION"),
        option_env!("TRACEBOOK_CANDIDATE_SNAPSHOT"),
    ).unwrap_or_else(|error| {
        eprintln!("rebuild with both TRACEBOOK_CANDIDATE_REVISION and TRACEBOOK_CANDIDATE_SNAPSHOT or neither: {error}");
        std::process::exit(2)
    });
    std::process::exit(run_with_source(identity, source, Adapter::new));
}
