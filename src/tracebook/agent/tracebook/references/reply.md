# Return a case reply

Expect `tracebook.agent_case`, schema 1 for recordings or 2 for two builds. Match the originating version and requested task. Read `reply_shape` as a schema with placeholders. Never send the placeholder text. Do not modify the case to make a response pass.

- Copy the exact `case_id`, task and integer `schema_version` from the case. Use `tracebook.agent_reply`.
- **Findings without a `trace`:** for **every** supplied capture, copy the source digest and integer counts, the entire violations histogram and the first example’s physical line as `first_line`. For a clean capture use JSON null and an empty histogram. The example list can be truncated. Never derive totals by counting examples.
- **Explain** the earliest contradiction, or describe what a clean sample covers. **Review** both sides, distinguishing changed observations from missing evidence. Neither task includes a proposal.
- **Regression with a `trace`** compares two builds of one engine. Its findings are an exact copy of `captures`, and the steps are in [Propose orders for two builds](#propose-orders-for-two-builds).
- **Regression without a `trace`** is the bundled iceberg case and adds only `proposal`. Select a new integral offer from 4 through 64. Set total to the offer plus one and display to one. Explain how many peaks trade and why a one-lot witness sell matters. The CLI generates Go from this data. Never embed source code, a command, an approval flag or a claimed outcome.

## Propose orders for two builds

The original build fails `trace` and the corrected build passes it. Return new orders in `proposal.events` that do the same for the same reason.

1. Replay `trace` by hand through `captures.original.event_index`, which counts from 1 and includes that event. Compare `at_failure.reference` with `at_failure.original` to see the trades and book each one reported there.
2. State the rule the original breaks in one sentence, such as “a cancelled order can still trade”. Check it against every earlier event, since both engines agreed on those. If two rules fit, prefer orders that fail under either.
3. Reach the same rule another way. Swap sides, use another operation that breaks the same rule, or make the failure depend on an order the supplied trace does not have. An extra order counts only if the failure disappears without it. Renaming IDs, owners or symbols, or adding orders around the supplied ones, counts as the supplied failure. Changing only prices or sizes is accepted but adds little.
4. Predict the trades and the book under the rules below and under the original’s broken rule. If the predictions are equal, the proposal will not reproduce the defect.
5. Leave out behavior that `trace` does not need. Self-trades, unfillable fill-or-kill orders and uneven pro-rata splits can make both builds differ for unrelated reasons. Use them when the defect depends on them.

### What counts as the same failure

After each event the outcome is compared first, then the trades, then the book. The first of these that differs sets the symptom, so an earlier difference hides a later one. Every sign that applies is listed, and the lists must match. Swapping bids and asks keeps them.

| `symptom` | Observed in the original |
| --- | --- |
| `A instead of B` | The order was accepted or rejected differently |
| `too much traded`, `too little traded` | The total filled quantity differs |
| `same quantity, allocated differently` | The same total went to other orders, or in another sequence |
| `different prices`, `traded in another symbol` | The same orders traded, but at other prices or in another book |
| `extra orders resting`, `orders missing from the book` | An order rests that should not, or the reverse |
| `different queue order`, `different remaining quantity`, `orders resting at another price`, `orders resting on the other side` | The same orders rest, but in another state |
| `fills name an unknown order`, `book names an unknown order` | An ID appears that was never submitted |

### Rules both builds are held to

- **Priority:** best price, then the order that arrived first. A partial fill and `reduce` keep the place in the queue. `replace` cancels and re-enters at the back. Trades print at the resting order’s price.
- **`pro_rata`:** orders at one price share the fill by size. Avoid uneven splits, which depend on rounding.
- **`CANCEL_RESTING`:** an incoming order cancels its owner’s resting order when it reaches it, then continues. Under `pro_rata`, all of the owner’s orders at a price go before the split.
- **`CANCEL_INCOMING`:** the incoming order stops when it reaches its owner’s resting order, and earlier fills stand. Under `pro_rata`, it first trades with the other owners at that price, then stops.
- **`NONE`:** an owner can trade with itself.
- **`IOC`** fills what it can and drops the rest. **`FOK`** fills completely or does nothing. Under `CANCEL_RESTING` or `CANCEL_INCOMING`, own orders and anything the policy would stop it from reaching do not count as available. Under `NONE` they do. An unfilled `FOK` is accepted with no trades.

### Event fields

Use 1 to 64 events. Leave out anything not listed. `price` may be omitted from `replace` to keep it.

```json
{"op": "new", "symbol": "X", "order_id": 1, "side": "BUY", "order_type": "LIMIT", "price": 100, "quantity": 5, "owner": 1}
{"op": "reduce", "symbol": "X", "order_id": 1, "quantity": 2}
{"op": "replace", "symbol": "X", "order_id": 1, "quantity": 3}
{"op": "cancel", "symbol": "X", "order_id": 1}
```

`order_type` is `LIMIT`, `MARKET`, `IOC` or `FOK`. `reduce` takes the amount to remove. `replace` takes the new total. `check_reply` confirms the form and runs nothing. If you cannot run commands, stop after saving the reply and say that it is unverified.

Save one JSON object as `reply.json` in the agreed workspace without overwriting an existing file. Return reasoning separately. With MCP, send the file’s UTF-8 text as the `reply_json` argument to `check_reply`. Review any inconsistency against the source. Do not repeatedly guess values.

## Independent verification

From the original environment, repeat the same task, input paths, revisions, control and row disclosure options used to generate the case. Without them, the default is the public regression. A packet alone cannot prove the original private recording. Never reconstruct a private source from redacted fields.

For the public regression, preview the generated test with

```sh
tracebook agent verify reply.json --test-out status_test.go
```

For the bundled case, when execution is requested, run

```sh
tracebook agent verify reply.json --run-native --output receipt.json
```

For two builds, repeat the `--trace`, `--original-cmd`, `--corrected-cmd`, `--include-rows`, `--workdir` and matching options used to create the case, and add `--run-native --test-out regression.jsonl`. Exit 0 means `verified`. Exit 1 means both builds ran and the proposal failed, so report the verdict and revise the reasoning before another attempt. Never describe an unverified proposal as a regression. A matching symptom does not prove a shared root cause.

The bundled command builds the pinned third-party Go modules locally and may fetch dependencies. It accepts data only. Report actual results for each original and local correction, including the two unchanged controls. Exit 2, a compiler failure, a missing pin or a mismatched case is **incomplete**. A successful recorded-only check says nothing about native execution or the quality of the prose. A supplied receipt is a claim until reproduced.
