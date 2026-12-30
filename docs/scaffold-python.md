# Bind a Python order book

A limit order at 100.004 stays at that price in PythonMatchingEngine.
Tracebook's default 0.01 tick puts it at 100. The
[110-line binding](../integrations/scaffold_python/engine.py) exposes this
difference on the first event of `tick-grid`.

The binding covers FIFO limit orders only. IOC, FOK and market instructions
are outside this trial. They stop the comparison as unsupported so a missing
adapter feature cannot count as a matching native rejection.

## Start an adapter

Keep a fresh Python 3.10–3.13 environment with this checkout installed.
Run these commands from the repository root.

```sh
work=$(mktemp -d)
tracebook scaffold python "$work/adapter"
cd "$work/adapter"
python -m py_compile engine.py
python test_engine.py
```

The final command fails until the engine is connected. Edit `engine.py`.
The generated file receives validated events, serves the protocol and
calculates the state hash from the native snapshots you return.

| Method | Return or responsibility |
| --- | --- |
| `__init__` | Open a clean native session. Declare unsupported settings immediately. |
| `submit` | Send the order. Return `applied(*fills)` in actual execution order. |
| `cancel`, `clear` | Preserve each market's lifecycle and report inactive IDs. |
| `reduce` | Subtract the supplied quantity. Partial reduction keeps priority. |
| `replace` | Treat the supplied quantity as an absolute size. Respect omitted fields. |
| `books` | Enumerate native orders by price and priority, including remaining size and owner. |
| `close` | Release resources when the engine requires it. |

Call `self.fill(symbol, buy_id, sell_id, price, size)` to describe a trade and
`self.resting(order_id, owner, price, remaining)` to describe an active order.
Use the caller's IDs even when the native engine assigns different ones.
An expected native refusal returns `rejected(code)`. An unimplemented hook
raises an error. A successful empty book is an observation and should only
be reported when you have actually queried the engine.

```sh
tracebook doctor . --only reduce --only replace --candidate python engine.py
tracebook doctor . --candidate python engine.py
```

## Reproduce the integration result

In a fresh environment with Tracebook installed, review the pinned
upstream code before running it. From the Tracebook checkout run

```sh
work=$(mktemp -d)
python -m pip install 'pandas>=2.3.3' 'PyYAML>=6.0.2'
git init -q "$work/upstream"
git -C "$work/upstream" fetch --depth 1 https://github.com/Surbeivol/PythonMatchingEngine.git \
  f94150294a85d7b415ca4518590b5a661d6f9958
git -C "$work/upstream" checkout --detach FETCH_HEAD
tracebook scaffold python "$work/adapter"
cp integrations/scaffold_python/engine.py "$work/adapter/"
export PYTHONPATH="$work/upstream"
tracebook run integrations/python_matching_engine/fifo-compatible.jsonl \
  --candidate python "$work/adapter/engine.py"
tracebook doctor "$work/adapter" --candidate python "$work/adapter/engine.py"
```

The 13-event trace passes. The last command returns 1 and shows
`expected '100'  observed '100.004'`. This is a difference in matching
contracts. The demo supports FIFO limit orders with self-trade prevention
disabled. Native trade arrays require IDs at most 2⁵³ − 1. The example
reads private linked lists at the stated upstream revision.

The first seven starter checks passed. A separate `fifo-limit-v1`
qualification with suite v2, seed 42 and 25 traces of 200 events reached
all ten capabilities and passed every generated trace. It passed only
two of three fixed cases. That failure supplied the eighth starter check.
