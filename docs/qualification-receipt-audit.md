# Historical qualification receipt audit, version 1

This local, read-only audit addresses four questions from [issue #85](https://github.com/Taz33m/tracebook/issues/85). Run it from a checkout on a private, stable copy of one run directory. Select the generation explicitly.

```sh
python -m experiments.qualification_receipt_audit baseline /local/baseline-run
python -m experiments.qualification_receipt_audit treatment /local/treatment-run
```

| Finding | Question the audit answers |
| --- | --- |
| 3939089000 | Does baseline metadata record an integer exit status of zero and an explicit false timeout flag? |
| 3939089002 | Do those same transport fields and the recorded terminal state support a treatment verdict? The audit reports the original verdict separately. |
| 3939089043 | Does baseline Claude metadata attribute a nonempty model ID to the transcript, or is observed identity missing? |
| 3939089045 | Does the recorded timeout match the V1 protocol budget of 7,200 seconds? |

The input for baseline is `metadata.json`. Treatment also requires
`pre-score-verdict.json` bound to the exact metadata bytes by SHA-256. The
verdict's protocol, kind, run ID and transport fields must agree. A missing
or contradictory verdict leaves the independently readable transport finding
in the output. The audit emits only fixed classifications. Keep inputs local.

Exit 0 means the selected receipt checks passed. Exit 1 means at least one
check found an adverse result. Exit 2 means evidence is missing, malformed,
unbound or from an unsupported generation, or that the platform lacks the
descriptor-relative, no-follow file access the audit relies on. Missing
evidence takes precedence in the exit code. When outcomes are mixed, read the
individual fields:

| Field | Finding | Values | Present for |
| --- | --- | --- | --- |
| `transport` | 3939089000, 3939089002 | `successful_exit`, `unsuccessful_exit`, `missing_or_invalid` | Every readable receipt |
| `v1_timeout_budget` | 3939089045 | `matches`, `differs`, `missing_or_invalid` | Every readable receipt |
| `model_receipt` | 3939089043 | `reported_from_transcript`, `missing_observed_identity` | Claude baseline runs only |
| `technical_verdict` | 3939089002 | `accepted`, `rejected`, `missing_or_invalid` | Treatment runs |
| `terminal_event` | 3939089002 | `completed`, `not_completed`, `missing_or_invalid` | Treatment runs with a bound verdict |

When no finding can be reported, a single `receipt` field replaces them:
`missing_invalid_or_unbound` or `unsupported_platform`.

`not_completed` covers the V1 runner's `completed-with-error-events`, `failed`
and `incomplete` states. Its `unreadable` state means the transcript could not
be read, so the audit reports `missing_or_invalid`, as it does for any state
the runner never wrote.

These classifications describe what the records say. Authenticity, transcript
attribution, semantic scoring, cohort completeness and effects on study
conclusions require independent evidence. In particular, a metadata claim of
transcript provenance still needs corroboration against the retained transcript.
The audit does not launch providers, authorize retries or alter eligibility.
V2 uses a different protocol and is outside this audit.

The other nine findings remain tracked individually in issue #85. They cover
routing, lifecycle and quarantine, snapshot and initial-workspace integrity,
path boundaries, and workspace artifact completeness. Synthetic test receipts
exercise this audit contract. Historical impact remains undetermined without
the private cohort records.
