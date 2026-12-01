# Matching-engine replay

<p>Candidate: <strong>historical orderbook-rs issue 88 adapter</strong> · 0.8.0@53b4d2b0+pricelevel-0.7.0</p>

**First difference at event 4.** Compared 4 of 4 events.

<table>
<thead><tr><th>Comparison at event</th><th>Field</th><th>Reference</th><th>Candidate</th></tr></thead>
<tbody>
<tr><td>4</td><td>$.observation.trades[0].buy_order_id</td><td>146075</td><td>185199</td></tr>
</tbody></table>

<p>candidate executions differ from the reference</p>

## Event replay

Showing events 1–4. Expand an event to inspect the input and ordered fills.

<details>
<summary>1 · Buy 68 FLASH LIMIT @ 33532 · order 146075</summary>

<table>
<thead><tr><th>Engine</th><th>Outcome</th><th>Resting orders</th><th>Fills</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>applied</td><td>1</td><td>0</td></tr>
<tr><td>Candidate</td><td>applied</td><td>1</td><td>0</td></tr>
</tbody></table>

**Input event**

<pre>{&quot;op&quot;: &quot;new&quot;, &quot;order_id&quot;: 146075, &quot;order_type&quot;: &quot;LIMIT&quot;, &quot;owner&quot;: -1, &quot;price&quot;: 33532.0, &quot;quantity&quot;: 68.0, &quot;side&quot;: &quot;BUY&quot;, &quot;symbol&quot;: &quot;FLASH&quot;, &quot;timestamp_ns&quot;: null}</pre>

</details>

<details>
<summary>2 · Buy 14 FLASH LIMIT @ 33532 · order 185199</summary>

<table>
<thead><tr><th>Engine</th><th>Outcome</th><th>Resting orders</th><th>Fills</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>applied</td><td>2</td><td>0</td></tr>
<tr><td>Candidate</td><td>applied</td><td>2</td><td>0</td></tr>
</tbody></table>

**Input event**

<pre>{&quot;op&quot;: &quot;new&quot;, &quot;order_id&quot;: 185199, &quot;order_type&quot;: &quot;LIMIT&quot;, &quot;owner&quot;: -1, &quot;price&quot;: 33532.0, &quot;quantity&quot;: 14.0, &quot;side&quot;: &quot;BUY&quot;, &quot;symbol&quot;: &quot;FLASH&quot;, &quot;timestamp_ns&quot;: null}</pre>

</details>

<details>
<summary>3 · Sell 13 FLASH LIMIT @ 33531 · order 925044</summary>

<table>
<thead><tr><th>Engine</th><th>Outcome</th><th>Resting orders</th><th>Fills</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>applied</td><td>2</td><td>1</td></tr>
<tr><td>Candidate</td><td>applied</td><td>2</td><td>1</td></tr>
</tbody></table>

<table>
<thead><tr><th>Engine</th><th>Fill</th><th>Buy order</th><th>Sell order</th><th>Symbol</th><th>Quantity</th><th>Price</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>1</td><td>146075</td><td>925044</td><td>FLASH</td><td>13</td><td>33532</td></tr>
<tr><td>Candidate</td><td>1</td><td>146075</td><td>925044</td><td>FLASH</td><td>13</td><td>33532</td></tr>
</tbody></table>

**Input event**

<pre>{&quot;op&quot;: &quot;new&quot;, &quot;order_id&quot;: 925044, &quot;order_type&quot;: &quot;LIMIT&quot;, &quot;owner&quot;: -1, &quot;price&quot;: 33531.0, &quot;quantity&quot;: 13.0, &quot;side&quot;: &quot;SELL&quot;, &quot;symbol&quot;: &quot;FLASH&quot;, &quot;timestamp_ns&quot;: null}</pre>

</details>

<details open>
<summary>4 · Sell 75 FLASH IOC @ 33517 · order 933919</summary>

<table>
<thead><tr><th>Engine</th><th>Outcome</th><th>Resting orders</th><th>Fills</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>applied</td><td>0</td><td>2</td></tr>
<tr><td>Candidate</td><td>applied</td><td>0</td><td>2</td></tr>
</tbody></table>

<table>
<thead><tr><th>Engine</th><th>Fill</th><th>Buy order</th><th>Sell order</th><th>Symbol</th><th>Quantity</th><th>Price</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>1</td><td>146075</td><td>933919</td><td>FLASH</td><td>55</td><td>33532</td></tr>
<tr><td>Reference</td><td>2</td><td>185199</td><td>933919</td><td>FLASH</td><td>14</td><td>33532</td></tr>
<tr><td>Candidate</td><td>1</td><td>185199</td><td>933919</td><td>FLASH</td><td>14</td><td>33532</td></tr>
<tr><td>Candidate</td><td>2</td><td>146075</td><td>933919</td><td>FLASH</td><td>55</td><td>33532</td></tr>
</tbody></table>

**Input event**

<pre>{&quot;op&quot;: &quot;new&quot;, &quot;order_id&quot;: 933919, &quot;order_type&quot;: &quot;IOC&quot;, &quot;owner&quot;: -1, &quot;price&quot;: 33517.0, &quot;quantity&quot;: 75.0, &quot;side&quot;: &quot;SELL&quot;, &quot;symbol&quot;: &quot;FLASH&quot;, &quot;timestamp_ns&quot;: null}</pre>

</details>

## Run details

<table>
<thead><tr><th>Engine</th><th>Name</th><th>Version</th><th>Language</th></tr></thead>
<tbody>
<tr><td>Reference</td><td>tracebook-reference</td><td>0.7.4</td><td>Python</td></tr>
<tr><td>Candidate</td><td>historical orderbook-rs issue 88 adapter</td><td>0.8.0@53b4d2b0+pricelevel-0.7.0</td><td>Rust</td></tr>
</tbody></table>

**Trace**

<pre>{&quot;file&quot;: &quot;flash-issue-88-reduced.jsonl&quot;, &quot;sha256&quot;: &quot;sha256:71ddb3f8d9c987b634bf0fed9a3fec688caaf7cb8a264a971037e5a8cf00d59d&quot;}</pre>

**Configuration**

<pre>{&quot;matching_algorithm&quot;: &quot;fifo&quot;, &quot;quantity_decimal_places&quot;: 0, &quot;self_trade_policy&quot;: &quot;NONE&quot;, &quot;tick_size&quot;: &quot;1&quot;}</pre>
