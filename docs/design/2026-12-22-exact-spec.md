# Design: an exact specification for the reference engine

**Status:** approved
**Date:** 2026-12-22

## Why

Tracebook tells engine authors whether their engine is right. Its answer is only
as good as its reference engine, and nothing independent checks that engine
today. Tests written alongside it, book-wide invariants, and agreement with
other engines are useful evidence, but the campaign generator uses the reference
to choose events, and the bundled suite stores inputs without expected results.

A throwaway 70-line exact matcher, written from
[the conformance contract](../conformance.md), was compared with the reference:

| Workload | Result on `main` (`9ecfb89`) |
| --- | --- |
| Existing three campaign profiles | 1,200 traces, 240,000 events, no difference |
| FIFO with small quantities, all order types, all self-trade policies | 6,000 traces, no difference |
| Three defects planted in the reference | All three caught |
| Fractional quantities of roughly 1,000 and above | Frequent differences |
| Replacements whose new price rounds to zero | Queue priority lost |

The last two rows are defects.

**Quantities.** The reference subtracts quantities as binary floats:

- `4096.02 - 2170.16` leaves `1925.860000000001`, not `1925.86`. Tracebook then
  reports a correct engine as non-conformant.
- When a taker exactly matched three resting makers, the reference wrongly
  rejected a fillable FOK in 375 of 3,002 random cases (12%). In others it left
  a tiny remainder resting.

Existing campaigns miss this because they only generate quantities that binary
floats represent exactly (0.5, 1, 2, 3, 5 and halves of them). The maintained
Rust and Go adapters already use exact integer lots (twelve and six decimal
places), so the reference is the outlier.

**Failed replacements.** With two bids resting at 1.00, replacing the first at
price 0.001 is correctly rejected, but the next sell fills the second bid. The
reference cancels the order before checking the rounded price, then restores it
at the back of the queue. Its own documentation says invalid input leaves the
original untouched.

## Goals

1. A short, readable, exact specification of FIFO matching that a person can
   review against the written contract.
2. CI fails if the reference and the specification disagree.
3. The reference is decimal-exact for FIFO within a stated range, and a rejected
   replacement changes nothing.
4. Engine authors can run a campaign that exercises realistic fractional sizes.
5. Every existing campaign ID, suite hash, trace hash and pinned qualification
   ID stays the same.

## Non-goals

- **Pro-rata.** The contract does not yet define its rounding precisely enough
  to specify independently. The specification refuses it explicitly.
- **Changing tick snapping.** Binary64 division with ties-to-even is already the
  documented rule. The specification follows it.
- **Formal proof, or any dependency on Rattle.** A small specification is the
  prerequisite for that and is useful without it.
- **Replacing the reference engine**, or publishing a release. Release is a
  separate decision.

**This fails if** the specification grows into a second engine nobody reads, or
if a published identity changes without a version bump.

## Approaches

**Where the exactness comes from**

| Option | Trade-off |
| --- | --- |
| **A. Decimal-exact operations, float storage (chosen)** | Each add or subtract converts through the number's shortest decimal text and back. Public types stay `float`. Exact up to 15 significant digits. |
| B. Store `Decimal` everywhere | Exact without that limit, but public `Order` and `Trade` fields change type, and user code mixing them with floats breaks. |
| C. Integer lots at twelve places | Matches the Rust adapters, but needs conversion at every public boundary and a fixed scale inside the general-purpose book. |

A was prototyped in a scratch copy, with both defects fixed. All 779 existing
tests passed (1 skipped) with no pinned hash edited, and every FIFO workload
agreed with the specification. CPU time per event rose by about 5%, close to
measurement noise. JSON events already enter Python as floats, so B and C would
not recover digits beyond 15 without a protocol change.

**What to do with the specification**

| Option | Trade-off |
| --- | --- |
| **Check the reference against it (chosen)** | Keeps the inspectable engine and its features. Two independent versions must agree. |
| Make it the reference | Simplest story, but it is slow by design, lacks pro-rata, and removes the second opinion. |
| Keep it only as a test helper | Less to maintain, but users could not read or run what backs the verdict. |

## Design

### 1. The specification

New module `src/tracebook/conformance/exact_spec.py`, shipped in the wheel.

- One plain list of resting orders per symbol, sorted when needed. Quantities
  are `Decimal`, built from the event number's shortest decimal text. No
  epsilons, cached totals or price-level index.
- Covers `new` (limit, market, IOC, FOK), `cancel`, `reduce`, `replace`,
  `clear`, duplicate and inactive IDs, multiple symbols, and all three
  self-trade policies under FIFO. Owner `-1` is anonymous.
- An unfillable FOK or an unfilled IOC or market remainder is an *applied* event
  with no resting order. A failed FOK changes nothing, including same-owner
  makers.
- Quantities with more than twelve decimal places are refused with a clear error.
- Prices follow the documented binary64 tick rule. A price that rounds to zero
  or below is rejected, and a rejected event changes nothing.
- Target: matching rules under 120 lines. If it needs more, simplify it before
  raising the limit.
- **Independence rule:** it must not import `tracebook.core.matching_engine`,
  `orderbook`, `price_level` or `replay`, nor call the reference adapter or the
  event-application code. It may use the `MarketEvent` input type and its enums,
  and the shared observation types in `conformance/model.py`. A test enforces
  this.
- A thin adapter exposes it through the existing engine-adapter interface. The
  current comparison, minimizer and failure reports then work on it unchanged,
  with the specification in the candidate position.

Shared normalization and hashing code is a remaining common dependency. Tests
therefore also compare raw trades and queues directly, not only hashes.

### 2. The reference fix

- New private module `src/tracebook/core/quantity.py` with exact add, subtract
  and sum.
- Use it for every quantity change in `order.py`, `price_level.py` and
  `matching_engine.py`: fills, level totals, FOK availability, and pro-rata
  totals and remainders. Pro-rata allocation ratios stay as they are.
- Public types, rejection codes and the wire protocol do not change.
- **FIFO uses a smallest lot of `1e-12`.** Today, amounts up to and including
  `1e-12` count as zero. That deletes a valid twelve-place remainder, and it lets
  a 1-unit order be reduced by 1.000000000001. FIFO will treat only amounts
  *below* `1e-12` as zero. Within the stated range that is exact. Outside it, a
  finer remainder is still dropped, so no order rests with a reported quantity
  of `0`. Pro-rata keeps its current tolerance.
- A new or replacement quantity below `1e-12` is rejected through the conformance
  interface. Exactly `1e-12` becomes valid for FIFO.
- `orderbook.py` validates a replacement's rounded price before cancelling the
  original, and uses the same smallest-lot rule.
- **Stated range:** FIFO results are exact when every order quantity and
  price-level total in the trace fits in 15 significant decimal digits on a
  shared decimal grid of no more than twelve places. At two decimals that is
  just under ten trillion. Document this in `docs/conformance.md`. Outside it,
  behaviour remains best effort, as today.

### 3. A new campaign profile

`fifo-decimal-v1` has the same lifecycle and capabilities as `fifo-limit-v1`,
with:

- quantities drawn uniformly from 0.01 to 20,000.00 in steps of 0.01;
- the same prices, from 99.98 to 100.02 at a tick size of 0.01;
- reductions of half the remaining quantity, rounded down to 0.01, or the full
  quantity when that would be zero;
- replacements that change price only, quantity only, or both. New quantities
  are always fresh draws, never added to the old one;
- the same event mix and queue-priority probe as `fifo-limit-v1`.

Two decimals and this size fit every maintained adapter. The Go adapter is the
tightest, at six decimal places with price ticks times lots limited to `int64`.

In a trial of this range, all 300 traces exposed the current defect, half of
them by event 8, and all 300 passed with the prototype.

The profile's definition must not add fields to the serialized form of existing
profiles, because that would change their campaign IDs. Qualification uses the
same fixed cases as `fifo-limit-v1`. The default profile and the captured
two-run evidence workflow stay on `fifo-limit-v1`.

### 4. Checks in CI

- **Specification against reference**, in the normal Python matrix: every
  profile, plus a test-only generator that picks events using the specification
  rather than the reference. It covers small and large quantities, all four
  order types, exact-fill FOKs, twelve-place remainders, off-grid prices, prices
  that round to zero, and each self-trade policy.
  Fixed seeds, about 15 seconds per Python version.
- **Planted defects:** newest-first matching, FOK that ignores size, and
  reduction that loses priority. Each must be caught, so the check cannot pass
  by doing nothing.
- **Regressions:** the `4096.02 / 2170.16` case, one exact-fill FOK the
  reference used to reject, the failed replacement above, and the
  1.000000000001 reduction.
- **Native engines:** run `fifo-decimal-v1` against the pinned Go and Rust
  adapters in their existing workflows. A disagreement is investigated and
  recorded, not hidden by narrowing the profile.

**When the two disagree,** the written contract decides. If the contract is
silent or ambiguous, clarify it first, in the same pull request, then fix
whichever side is wrong. Never change the specification only to make CI pass.

### 5. Documentation

- `docs/conformance.md`: the numeric range, the new profile, what checks the
  reference, and the rule that a rejected event leaves the book unchanged,
  including queue order.
- README: a short "Who checks the reference?" section linking to the
  specification and stating its limits.
- `CHANGELOG.md`: both defects, who they affected, and that existing published
  campaign results are unchanged.

## Done when

1. The specification and reference agree on every CI workload above, and each
   planted defect is caught.
2. All four regression cases fail on `9ecfb89` and pass after the fix.
3. The existing test suite passes without editing any pinned hash or ID.
4. `fifo-decimal-v1` has a recorded result for each pinned Go and Rust engine.
5. Reference CPU time per event on `fifo-full-v1` rises by no more than 10%,
   comparing the fastest of several alternating runs.

## Order of work

1. Specification, adapter and agreement tests on existing workloads.
2. Large-quantity tests and the four regressions, failing as expected.
3. The reference fixes, which make them pass.
4. The new profile and native runs.
5. Documentation.

Steps 1 to 3 form one pull request, and 4 and 5 a second.

## Left to the builder

Names of private helpers, how tests are split across files, exact seeds and
trace counts within the time budget, and how profile-specific prices and
quantities are wired into the generator.

## Known limits

- One author wrote the contract, the reference and the specification, so a
  shared misreading would pass. Maintainer review and, later, real exchange data
  address that; this design does not.
- Agreement on tested traces is evidence, not proof.
