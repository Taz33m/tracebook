# Exact Specification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Check Tracebook's reference engine against a short exact FIFO specification, fix the two defects that check exposed, and add a campaign with realistic fractional sizes.

**Architecture:** A naive `Decimal` matcher sits behind the existing engine-adapter interface, so `run_conformance` compares it with the reference unchanged. The reference keeps float-typed quantities but adds and subtracts them exactly. A new versioned campaign profile exercises two-decimal quantities.

**Tech Stack:** Python 3.10+, `decimal`, pytest, GitHub Actions; existing Go and Rust adapters.

**Spec:** [`docs/design/2026-12-22-exact-spec.md`](2026-12-22-exact-spec.md)

## Global Constraints

- Every existing campaign ID, suite hash, trace hash and pinned qualification ID stays the same. If a pinned value fails, fix the code, never the pin.
- Public types, rejection codes and the wire protocol do not change. No new dependencies. No release or version bump.
- The specification covers FIFO only, and its matching rules stay under 120 lines.
- When specification and reference disagree, `docs/conformance.md` decides. If it is silent, clarify it in the same pull request, then fix the wrong side.
- Python 3.10 to 3.13; `black` line length 100; `flake8`, `mypy` and `bandit` as in `.github/workflows/ci.yml`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.
- Ask the maintainer before pushing a branch, opening a pull request or merging.

## Review Focus

1. A quantity finer than twelve places reaches the specification: a clear error, not a silent rounding (Task 1).
2. A replacement price so large it overflows (`1e308`): rejected, original untouched, no exception (Task 3).
3. A replacement quantity below `1e-12`: rejected, original kept. Today the original silently disappears (Task 4).
4. A reduction leaving less than `1e-12`: the order is removed, never left resting as `0` (Task 4).
5. Pro-rata users see no change in tolerance (Task 4).

## Files

| File | Responsibility |
| --- | --- |
| `src/tracebook/conformance/exact_spec.py` (new) | Exact FIFO rules and their adapter |
| `src/tracebook/core/quantity.py` (new) | Exact float-in, float-out arithmetic and lot constants |
| `src/tracebook/core/{order,price_level,matching_engine,orderbook}.py` | Use that arithmetic; validate replacements first |
| `src/tracebook/conformance/{campaign,qualification}.py` | The new profile and its fixed cases |
| `tests/exact_spec_workloads.py` (new) | Trace generator driven by the specification |
| `tests/test_exact_spec.py`, `tests/test_reference_agreement.py`, `tests/test_quantity.py` (new) | Expected results; agreement and planted defects; arithmetic |

**Pull request 1** (branch `feature/exact-spec`) is Tasks 1 to 4. **Pull request 2** (branch `feature/fifo-decimal-profile`) is Tasks 5 to 7. Contract text and changelog entries for the fixes ship with the fixes, in pull request 1.

---

### Task 1: The exact specification

**Files:** Create `src/tracebook/conformance/exact_spec.py`; Test `tests/test_exact_spec.py`

**Interfaces — Produces:**
- `ExactFifoBook(tick_size: float, policy: SelfTradePolicy)` with `orders: List[SpecOrder]` in arrival order; `reachable(side: OrderSide, limit: Optional[Decimal]) -> List[SpecOrder]`, the opposite-side makers in matching order for a taker on `side`; and `apply(event: MarketEvent) -> Tuple[Optional[str], List[SpecTrade]]`, where the first item is a rejection code or `None`.
- `SpecOrder(order_id, side, price: Decimal, quantity: Decimal, owner)`; `SpecTrade(buy_order_id, sell_order_id, price, quantity)`.
- `ExactSpecAdapter(config: ConformanceConfig)`, implementing `EngineAdapter`, with `books: Dict[str, ExactFifoBook]` and metadata name `tracebook-exact-spec`, version `__version__`, language `Python`.

- [ ] **Step 1: Write the failing tests.** Expected values are written by hand, never copied from the reference.

```python
BUY, SELL = OrderSide.BUY, OrderSide.SELL

def new(i, side, qty, price=1.0, kind=OrderType.LIMIT, owner=-1):
    return MarketEvent("new", "X", i, side, kind, price, qty, owner)

def fills(events, config=None):
    """Per-event lists of (buy_id, sell_id, price, quantity) from ExactSpecAdapter."""

def resting(events, config=None):
    """(last rejection reason, [(order_id, price, remaining_quantity), ...])."""

def test_fifo_and_partial_fill():
    trades = fills([new(1, SELL, 1.0), new(2, SELL, 1.0), new(3, BUY, 1.5)])[2]
    assert trades == [(3, 1, "1", "1"), (3, 2, "1", "0.5")]

def test_reduce_keeps_priority_and_replace_loses_it():
    base = [new(1, SELL, 2.0), new(2, SELL, 2.0)]
    reduced = base + [MarketEvent("reduce", "X", 1, quantity=1.0), new(3, BUY, 1.0)]
    replaced = base + [MarketEvent("replace", "X", 1, quantity=1.0), new(3, BUY, 1.0)]
    assert fills(reduced)[3] == [(3, 1, "1", "1")]
    assert fills(replaced)[3] == [(3, 2, "1", "1")]

def test_unfillable_fok_is_applied_and_changes_nothing():
    events = [new(1, SELL, 1.0), new(2, BUY, 1.000000000001, kind=OrderType.FOK)]
    assert resting(events) == (None, [(1, "1", "1")])

@pytest.mark.parametrize("policy,trades,left", [
    ("NONE", [(3, 1, "1", "1"), (3, 2, "1", "1")], []),
    ("CANCEL_RESTING", [(3, 2, "1", "1")], [(3, "1", "1")]),
    ("CANCEL_INCOMING", [], [(1, "1", "1"), (2, "1", "1")]),
])
def test_self_trade_policies(policy, trades, left):
    config = ConformanceConfig(self_trade_policy=SelfTradePolicy[policy])
    events = [new(1, SELL, 1.0, owner=7), new(2, SELL, 1.0, owner=8), new(3, BUY, 2.0, owner=7)]
    assert fills(events, config)[2] == trades
    assert resting(events, config)[1] == left

def test_binary64_tick_rule():
    assert resting([new(1, BUY, 1.0, price=1.015)])[1] == [(1, "1.01", "1")]

def test_rejected_replacement_changes_nothing():
    events = [new(1, BUY, 1.0), new(2, BUY, 1.0), MarketEvent("replace", "X", 1, price=0.001)]
    assert resting(events) == ("INVALID_REPLACEMENT", [(1, "1", "1"), (2, "1", "1")])

def test_refuses_what_it_does_not_define():
    with pytest.raises(ConformanceError, match="FIFO only"):
        ExactSpecAdapter(ConformanceConfig(matching_algorithm="pro_rata"))
    with pytest.raises(ConformanceError, match="twelve decimal places"):
        ExactSpecAdapter(ConformanceConfig()).apply(new(1, BUY, 1e-13), 1)

def test_does_not_import_the_engine():
    """Parse exact_spec.py with ast. No import may name matching_engine, orderbook,
    price_level, replay, reference or _apply_event."""
```

  Also add `test_remaining_rejections_and_iocs`: a duplicate active ID gives `DUPLICATE_ORDER_ID`; cancelling an unknown ID gives `ORDER_NOT_ACTIVE`; reducing 1 by 1.000000000001 gives `INVALID_ORDER`; IOC and MARKET remainders do not rest; `clear` on one symbol leaves another untouched; two owner `-1` orders trade under `CANCEL_INCOMING`.

- [ ] **Step 2: Run them.** `python -m pytest tests/test_exact_spec.py --no-cov -q`. Expected: import error for `exact_spec`.

- [ ] **Step 3: Implement the module.** Decisions the tests do not fix:
  - Read quantities with `Decimal(repr(value))`. Snap prices with `Decimal(round(price / tick_size)) * Decimal(repr(tick_size))`.
  - Find makers with a stable sort by price over the arrival-ordered list. No indexes or caches: readability is the point.
  - Rejections use the codes in `docs/conformance.md`. Validate a replacement completely before removing the original.
  - A book is created on the first `new` or `clear` for a symbol, even if the `new` is rejected. Cancel, reduce and replace never create one.
  - Build `Observation` and `BookState` from the types in `conformance/model.py`, rounding output to `config.quantity_decimal_places`.

- [ ] **Step 4: Run them again.** Expected: all pass. Then run `black --check`, `flake8` and `mypy` on the new files.

- [ ] **Step 5: Commit** `Add an exact FIFO specification`.

### Task 2: Prove the check catches defects

**Files:** Create `tests/exact_spec_workloads.py`, `tests/test_reference_agreement.py`

**Interfaces — Consumes:** `ExactSpecAdapter`, `ExactFifoBook.reachable`. **Produces:** `spec_trace(kind: str, seed: int, events: int = 120, bad_prices: bool = True) -> List[MarketEvent]` and `KINDS = ("halves", "tenths", "large", "smallest")`.

- [ ] **Step 1: Write the campaign agreement test.** For each existing profile and seeds 0 to 4, 200 events: `run_conformance(trace, ExactSpecAdapter, profile.config).conformant`.

- [ ] **Step 2: Write the planted-defect test.** Generate the five `fifo-full-v1` traces *before* patching, then patch the reference with `monkeypatch`:

| Defect | Patch | At least one trace must diverge in |
| --- | --- | --- |
| Newest first | `PriceLevel.get_first_order_id` returns the last key | `trades` |
| FOK ignores size | `MatchingEngine._can_fully_fill` returns `True` | `trades` |
| Reduce loses priority | `PriceLevelManager.update_order_quantity` moves a surviving order to the tail | `book_state` |

- [ ] **Step 3: Write `spec_trace`.** It uses `random.Random(seed)` and picks active orders only from an `ExactSpecAdapter`, never the reference. One symbol, owners 0 to 3, prices 99.97 to 100.03 with occasional 99.997, 100.004 and 100.015.
  - Mix: about 62% new (LIMIT, MARKET, IOC, FOK weighted 6:1:1:2), 12% cancel, 12% reduce, 10% replace, 3% duplicate ID, 1% clear. 70% of FOKs ask for exactly the reachable quantity.
  - `halves` draws from 0.5, 1, 2, 3, 5; `tenths` from 0.1 to 5.9; `large` from 100,000.00 to 9,000,000.00 by 0.01; `smallest` mixes 1 to 5 lots of `1e-12`, amounts within three lots of 1, and random twelve-place values below 100.
  - With `bad_prices`, one replacement in five uses price 0.001.

- [ ] **Step 4: Write the generated agreement test** for `halves` and `tenths` with `bad_prices=False`, each self-trade policy, seeds 0 to 9.

- [ ] **Step 5: Run** `python -m pytest tests/test_reference_agreement.py --no-cov -q`. Expected: all pass on the unmodified reference, in under 15 seconds.

- [ ] **Step 6: Commit** `Check the reference against the exact specification`.

### Task 3: A rejected replacement changes nothing

**Files:** Modify `src/tracebook/core/orderbook.py` (`replace_order`), `docs/conformance.md`, `CHANGELOG.md`; Test `tests/test_reference_agreement.py`, `tests/test_exact_spec.py`

- [ ] **Step 1: Write the failing tests.** Turn on `bad_prices` in Task 2's generated agreement test, and add:

```python
@pytest.mark.parametrize("price", [0.001, 1e308])
def test_rejected_replacement_leaves_the_book_alone(price):
    book = OrderBook("X", tick_size=0.01)
    log, seen = book.start_recording(), []
    first = book.submit_limit_order(BUY, 1.0, 1.0).order
    second = book.submit_limit_order(BUY, 1.0, 1.0).order
    book.register_order_callback(lambda *args: seen.append(args))
    before = (len(log.events), dict(book.stats))
    assert not book.replace_order(first.order_id, price=price).accepted
    queue = [order.order_id for order in book.get_resting_orders(BUY)]
    assert queue == [first.order_id, second.order_id]
    assert (len(log.events), dict(book.stats)) == before and seen == []
```

- [ ] **Step 2: Run them.** Expected: `ValueError` for 0.001, `OverflowError` for 1e308, and `book_state` divergences in the generated test.

- [ ] **Step 3: Fix it.** Call `self._snap_order_price(replacement_order)` inside the existing `try` that builds the replacement, before the cancel. Its `except` already returns a structured rejection.

- [ ] **Step 4: Document it.** Add to "Canonical Semantics" in `docs/conformance.md`: "A rejected event leaves the book unchanged, including queue order." Add an Unreleased changelog entry naming who was affected: callers replacing an order at a price that rounds to zero.

- [ ] **Step 5: Run** the new tests and `tests/test_tick_grid.py`. Expected: all pass. **Commit** `Keep queue priority when a replacement is rejected`.

### Task 4: Exact quantities

**Files:** Create `src/tracebook/core/quantity.py`, `tests/test_quantity.py`; Modify `src/tracebook/core/{order,price_level,matching_engine,orderbook}.py`, `docs/conformance.md`, `CHANGELOG.md`; Test `tests/test_reference_agreement.py`

**Interfaces — Produces:** `add(a: float, b: float) -> float`, `sub(a: float, b: float) -> float`, `total(values: Iterable[float]) -> float`, `MIN_QUANTITY = 1e-12`, `PRO_RATA_DUST = MIN_QUANTITY`, `FIFO_DUST = math.nextafter(MIN_QUANTITY, 0.0)`. An amount is "nothing left" when `amount <= dust`.

- [ ] **Step 1: Write the failing tests.** Extend generated agreement to all four `KINDS`, and add:

```python
REGRESSIONS = {
    "fill-residue": [new(1, BUY, 4096.02), new(2, SELL, 2170.16)],
    "exact-fok": [new(1, SELL, 9412.35), new(2, SELL, 9008.75), new(3, SELL, 1661.72),
                  new(4, BUY, 20082.82, kind=OrderType.FOK)],
    "over-reduce": [new(1, BUY, 1.0), MarketEvent("reduce", "X", 1, quantity=1.000000000001)],
    "smallest-lot": [new(1, BUY, 1.000000000001), new(2, SELL, 1.0), new(3, SELL, 1e-12)],
}

@pytest.mark.parametrize("name", REGRESSIONS)
def test_quantity_regressions(name):
    assert run_conformance(REGRESSIONS[name], ExactSpecAdapter).conformant

def test_replacement_below_the_smallest_lot_keeps_the_original():
    book = OrderBook("X")
    order = book.submit_limit_order(BUY, 1.0, 1.0).order
    assert not book.replace_order(order.order_id, quantity=5e-13).accepted
    assert book.get_order(order.order_id).remaining_quantity == 1.0

def test_remainder_below_the_smallest_lot_never_rests():
    book = OrderBook("X")
    order = book.submit_limit_order(BUY, 1.0, 1.0).order
    assert book.reduce_order(order.order_id, 0.9999999999995)
    assert book.get_order(order.order_id) is None

def test_pro_rata_keeps_its_tolerance():
    book = OrderBook("X", matching_algorithm="pro_rata")
    order = book.submit_limit_order(BUY, 1.0, 1.0).order
    assert book.reduce_order(order.order_id, 1.000000000001)
    assert book.get_order(order.order_id) is None
```

  In `tests/test_quantity.py`: `sub(4096.02, 2170.16) == 1925.86`, `add(0.1, 0.2) == 0.3`, `total([9412.35, 9008.75, 1661.72]) == 20082.82`, `total([]) == 0.0`, `sub(1.000000000001, 1.0) == 1e-12`.

- [ ] **Step 2: Run them.** Expected: `test_quantity.py` fails on import. The four regressions, the replacement test, and the `large` and `smallest` kinds fail. The last two tests above already pass; they guard behaviour that must not change.

- [ ] **Step 3: Implement `quantity.py`** by converting each float with `Decimal(repr(float(value)))` and returning `float`.

- [ ] **Step 4: Use it.** Replace every quantity `+=`, `-=` and `sum` in the four core files. Leave pro-rata allocation ratios alone. Then replace the `1e-12` thresholds:
  - `MatchingEngine` sets `self.dust` (`PRO_RATA_DUST` for pro-rata, otherwise `FIFO_DUST`) before creating its `PriceLevelManager`s, and passes it as a new keyword `dust: float = FIFO_DUST`. `self.dust` replaces the module constant `EPSILON`.
  - `Order.is_filled` becomes `self.remaining_quantity < MIN_QUANTITY`.
  - `OrderBook` compares with `self.matching_engine.dust`. Excess checks become `sub(requested, available) > dust`, because adding a tolerance to a float hides the last lot.
  - `replace_order` also raises inside Task 3's `try` when the replacement quantity is `<= dust`.

- [ ] **Step 5: Document it.** In `docs/conformance.md`, state the range: FIFO is exact when every order quantity and price-level total fits in 15 significant digits on a shared grid of at most twelve places; outside it, best effort. Add a changelog entry: who was affected (fractional quantities from roughly 1,000 up) and that published campaign results are unchanged.

- [ ] **Step 6: Run the whole CI sequence** from `.github/workflows/ci.yml`. Expected: every test passes with no pinned value edited.

- [ ] **Step 7: Measure cost.** Replay five 200-event `fifo-full-v1` traces through `ReferenceEngineAdapter`, timed with `time.process_time`, alternating `9ecfb89` and this branch at least six times. Compare the fastest of each. Expected: no more than 10% slower (the prototype was about 5%).

- [ ] **Step 8: Commit** `Make FIFO quantity arithmetic exact`. Ask before pushing and opening pull request 1.

### Task 5: The `fifo-decimal-v1` profile

**Files:** Modify `src/tracebook/conformance/campaign.py`, `src/tracebook/conformance/qualification.py`; Test `tests/test_conformance_campaign.py`, `tests/test_reference_agreement.py`, `tests/test_conformance_qualification.py`

- [ ] **Step 1: Write the failing tests.**
  - `campaign_profile_names()` returns `("fifo-decimal-v1", "fifo-full-v1", "fifo-limit-v1", "fifo-partial-fill-v1")`. This list is the one existing expectation that changes.
  - The profile's `to_dict()` has the same keys as `fifo-limit-v1`, and equal `config`, `order_types`, `capabilities` and `symbols`.
  - Over seeds 0 to 4, 200 events: outside the probe symbol, every quantity is a whole number of cents from 0.01 to 20,000.00, some quantity exceeds 1,000 and has cents, and every price is 99.98 to 100.02. Semantic coverage is 10/10.
  - `qualification_case_names("fifo-decimal-v1")` equals the `fifo-limit-v1` cases.
  - Add the profile to Task 2's campaign agreement test.

- [ ] **Step 2: Run them.** Expected: unknown profile errors.

- [ ] **Step 3: Implement it.** Description: "The fifo-limit-v1 lifecycle with two-decimal quantities from 0.01 to 20,000.00." Select the behaviour by profile name, as `fifo-partial-fill-v1` already does; do not add a field to `CampaignProfile`. For this profile only:
  - quantity is `Decimal(1 + rng.randbelow(2_000_000)).scaleb(-2)`;
  - a reduction is half the remainder rounded down to 0.01, or all of it when that is zero;
  - both replacement modes that set a quantity use a fresh draw.

  Other profiles must make exactly the same random draws as before.

- [ ] **Step 4: Run** the three test files. Expected: all pass, with existing trace and campaign hashes untouched. Then pin the new profile's seed-42, 80-event trace hash beside the existing one.

- [ ] **Step 5: Commit** `Add the fifo-decimal-v1 campaign profile`.

### Task 6: Run it on real engines

**Files:** Modify `.github/workflows/{intrepid-orderbook,gocronx-matcher,orderbook-rs}.yml`, the README in each of `integrations/{intrepid_orderbook,gocronx_matcher,orderbook_rs}/`; Test `tests/test_external_integrations.py`

- [ ] **Step 1: Build each adapter** with its workflow's own command, then run:

```bash
tracebook-conformance qualify --profile fifo-decimal-v1 --seed 42 --traces 25 \
  --events-per-trace 200 --max-minimize-runs 100 \
  --candidate-cmd "$ADAPTER" --output-dir "$REPORT_ROOT/fifo-decimal"
```

  Expected: `Qualification: PASS`, 3/3 fixed, 25/25 traces, 10/10 coverage for all three. The prototype passed on all three. If one diverges, stop and investigate; do not narrow the profile.

- [ ] **Step 2: Write failing assertions** in `tests/test_external_integrations.py` that each workflow contains `--profile fifo-decimal-v1` and the `qualification_id` and `campaign_id` from Step 1.

- [ ] **Step 3: Add a "Qualify fifo-decimal-v1" step** to each workflow's main job, in the style of the existing `fifo-limit-v1` step. Assert `qualified`, both IDs, 28 candidate runs, 5,000 events and coverage 1.0. Record the result in each README. In `gocronx_matcher/README.md`, widen "The public qualification claim is only `fifo-limit-v1`" to name both profiles.

- [ ] **Step 4: Run** `tests/test_external_integrations.py` and `tests/test_integration_workflow_coverage.py`. Expected: pass. **Commit** `Qualify maintained adapters on decimal quantities`.

### Task 7: Explain who checks the reference

**Files:** Modify `README.md`, `docs/conformance.md`, `.github/ISSUE_TEMPLATE/engine_qualification.yml`, `CHANGELOG.md`

- [ ] **Step 1: Add `fifo-decimal-v1`** to both profile tables and the fixed-case table, and to the issue template's profile list.

- [ ] **Step 2: Add "Who Checks The Reference?"** after "Reference Semantics" in the README, in under 120 words: the specification is short, exact, shares no matching code with the engine and runs in CI; link to `exact_spec.py` and the design. State the limits: FIFO only, same authors, tested agreement rather than proof. Put the fuller version in `docs/conformance.md`, including the disagreement rule.

- [ ] **Step 3: Run the whole CI sequence** again. Expected: pass. **Commit** `Document how the reference is checked`. Ask before pushing and opening pull request 2.
