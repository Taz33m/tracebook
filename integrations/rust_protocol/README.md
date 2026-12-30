# Shared Rust Adapter Protocol

This private crate owns Tracebook protocol v1 framing, validation, canonical
book-state serialization, hashing, and the stdin/stdout server loop used by the
native Rust engine adapters.

The crate also supplies the exact `QuantityEncoding` boundary shared by
`orderbook_rs` and `gocronx_matcher`. Quantities become integer native lots at a
fixed twelve decimal places, independently of `quantity_decimal_places`.
That protocol setting controls half-even rounding of output quantities only;
it never changes submitted order, reduction, or replacement quantities.

The individual input range is positive `u64` lots: from `0.000000000001` through
`18446744.073709551615`. Inputs with additional non-zero decimal places or a
larger scaled value are rejected before native submission. Scientific notation
and insignificant trailing zeros are handled exactly. Parsing uses checked
integer arithmetic rather than a decimal parser that could silently round a
long mantissa into range. Each native engine retains its own capacity limits.

The fixed twelve-place scale preserves the native lots used by existing
default-precision qualification workloads. Other numeric configurations remain
unqualified. For example, output precision eighteen exposes the native exact
remainder `0.2` after `0.3 - 0.1`, while the binary64 reference reports
`0.19999999999999998`. The adapters preserve native results, including such
differences; they do not imitate the reference's arithmetic to obtain a pass.

Engine-specific crates implement `EngineAdapter` and provide a constructor.
They must not copy protocol frames or server behavior locally. This keeps every
Rust candidate on the same observation contract while leaving matching and
translation semantics inside each adapter.

Run its isolated checks with:

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

## Source-bound binaries

Existing adapters using `EngineIdentity { name, version }` and `run` keep their
original v1 ready frame. An evidence adapter can opt into source metadata
with `run_with_source(identity, source, factory)`. Set `source` from
`SourceIdentity::from_options` using two `option_env!` calls in the adapter
binary. See the [generated main](../../src/tracebook/scaffold/rust/project/src/main.rs).
Keep both values absent for ordinary builds. A pinned build requires a
nonempty revision and a canonical `sha256:` snapshot ID with 64 lowercase
hex digits. Treat an invalid pair as a startup error.

When supplied with an expected identity, the host checks the engine name,
revision and snapshot on `ready` before the first event. Ordinary comparisons
allow unpinned engines. Build the candidate from the captured
directory and check its contents separately. An adapter can report any string,
so identity metadata alone cannot establish which source the compiler read.
