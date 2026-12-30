# Compare two engine replays

Open the [replay viewer](https://taz33m.github.io/tracebook/) and select
**Compare** beside **Affected** and **Fixed**. At event 4 the first buyer
in build A is `#185199`. In B it is `#146075`. Each engine traded 69 units
and ended with the same state hash. The crossing lines show which fills
traded places. Select **Reference / A** and **Reference / B** to see which
build followed the reference order.

## Open your own captures

Choose **Open replay** and select two files together, or drop both onto
the page. If one local replay is already open, select **Compare with
another replay**. Each file can be up to 5 MB (5,000,000 bytes).

| How you captured the run | Files to open together |
| --- | --- |
| `just investigate` | `candidate.json` and `control.json` in the review directory |
| `tracebook-conformance compare --output-dir review` | `baseline.json` and `candidate.json` in one case directory such as `review/case-0001/` |
| A reduced comparison | Both files in the same case’s `reduced/` subdirectory |
| Two `run --replay-output` invocations | The two exported replay JSON files |

The browser assigns A and B in the order it receives the files. Check the
names and versions on the cards. **Swap builds** reverses the columns.
**Open A only** or **Open B only** keeps the current event when available
and otherwise selects the nearest captured event.

## Reproduce a missing bid

From a checkout with the [development environment](../CONTRIBUTING.md)
active and Just installed, use the bundled test adapter that hides order
77. Run the following in a POSIX shell on Linux or macOS.

```sh
dir=$(mktemp -d)
printf '%s\n' '{"op":"new","symbol":"X","side":"BUY","order_id":77,"quantity":1,"price":10}' > "$dir/orders.jsonl"
just investigate "$dir/orders.jsonl" \
  "python tests/fixtures/faulty_conformance_adapter.py" \
  "python examples/conformance_adapter.py" "$dir/review"
printf 'Open both replays in %s/review\n' "$dir"
```

Open the two captures from that review. The failing side shows
`$.state.books[0].bids` with zero bids. The reference and control kept one.
**Compare resting state** shows the three hashes. The first event has no
earlier observation to display.

To see a repair on the same input, use the faulty adapter as the baseline.

```sh
tracebook-conformance compare "$dir/orders.jsonl" \
  --baseline-cmd "python tests/fixtures/faulty_conformance_adapter.py" \
  --candidate-cmd "python examples/conformance_adapter.py" \
  --output-dir "$dir/comparison"
```

The command reports one fixed case. Open the two replays under
`$dir/comparison/case-0001/`. This time the candidate keeps the bid.

## Interpret the evidence

- Each card shows that run’s verdict against its reference. **A / B**
  compares the two build observations directly. An adapter error can
  occur even when the observations shown agree.
- Each capture retains at most the last eight attempted events. The
  viewer starts at the first observed build difference in the overlap,
  or the last shared event if there is none. **Shared events only** hides
  one-sided history. A missing observation has no measured fill count.
- Left and right arrows step through events. With a comparison button
  focused, up and down switch views. In the event list, Home and End
  select the first and last visible event.
- **Run details** shows the trace hash, matching settings and full engine
  identifiers. **Inspect event JSON** in A / B shows both original frames,
  even while **Align matching fills** rearranges the displayed rows.

If a file fails to open, the previous view remains available. Select
`tracebook.replay.v1` captures. Files such as `comparison.json`,
`verification.json` and `proof.json` contain reports. The trace hash, event
total and settings must match. Shared input events and reference
observations must agree. If two nonempty windows have no common event,
inspect them individually or export both on the same shorter input.

The browser reads local files without uploading them. It displays recorded
evidence and cannot establish that the files are authentic. To use a local
copy, run `python -m http.server 8000 --bind 127.0.0.1 --directory viewer`
from the checkout and visit [localhost](http://127.0.0.1:8000/).
