# Work from native evidence

## Native recording

Run `tracebook check-state recording.jsonl --json` on a selected native capture. Exit 0 means consistent observations, 1 means a contradiction and 2 means input or I/O failure. Keep the original bytes including blank lines. A change to formatting changes the digest. Check terminal-to-active transitions within a session and quantity accounting before inferring a cause.

For an agent review, export the selected recording with `tracebook agent export --input original.jsonl --revision "$ORIGINAL" --control control.jsonl --control-revision "$CONTROL" --task review --output case.json`. Use full lowercase commit IDs. Caller-provided pins are assertions, not proof of execution. For one file omit the two control flags and use `--task explain`.

## Matching-engine replay

`tracebook demo` audits bundled recordings. It succeeds when the expected contradictions **and** clean observations reproduce. It does not build the engines. `tracebook-conformance fifo-proof --output reduced.jsonl` rebuilds the historical Rust pair with Rust 1.88 and may fetch pinned dependencies. Use it for a requested historical proof. Distinguish the event in the original input from the index in the reduced trace.

For a user-selected adapter, inspect the profile and its tick size, quantity precision, time-in-force semantics and self-trade policy. Start with the first unequal field at the same event. Compare the native observation with the normalized response to test translation error. Distinguish an adapter process failure from a semantic divergence. Keep submitted identifiers through replacements.

With an original and a corrected build, export a case that lets you propose and check a new regression. Run `tracebook agent export --trace failing.jsonl --original-cmd "$BEFORE" --corrected-cmd "$AFTER" --include-rows --output case.json`. This runs both adapters, so confirm the user approved those commands.

## Revision-bound qualification

Use the user's expected revision obtained independently of the evidence packet. From a fresh output location run `tracebook-conformance evidence-verify evidence-plan.json --expected-revision "$REVISION" --output verified.json`. A consistent packet for a different revision is stale. Inspect both `runs` entries in the single workspace manifest. Compare their qualification reports, fixed cases, generated traces and semantic coverage. Report the profile and uncovered cases. Never use a limit-only result to claim full order-type support.

Check `tracebook-conformance qualify-pair --help` for the installed interface before a fresh run. Only build approved candidate sources and adapters. Preserve existing evidence separately from new output. Never fill a missing observation with a reference result.
