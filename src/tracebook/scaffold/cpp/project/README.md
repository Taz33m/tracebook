# Connect a C++ FIFO book

Use a C++17 compiler, Python development headers and the Python environment
where you installed Tracebook. On macOS or Linux, run the following here.

```sh
python -m pip install -r requirements.txt
python build.py
python test_engine.py Hooks.test_cancel
```

The build uses pybind11. The test should fail with `implement Book::cancel`
until you bind an engine. To start, open [engine.hpp](engine.hpp), set
`Book::name`, `version` and `lot_places`, and keep one native book per
symbol. Implement `snapshot` and `submit`, rebuild and run these checks.

```sh
python build.py
python test_engine.py Hooks.test_snapshot Hooks.test_submit
tracebook run checks/limit.jsonl --candidate python adapter.py
```

[The types](native.hpp) use unsigned 64-bit source IDs, price ticks and lots.
Owners are signed. `At` carries the event index and optional nanoseconds.
One unit is `10^lot_places` lots. Positive off-grid quantities fail. Zero ticks
or lots on new or replace mean invalid input. Keep omitted change fields.

| Hook | Native observation |
| --- | --- |
| `submit` | Return `Fills{}` on acceptance without a trade, or every fill in execution order with source IDs and maker prices. |
| `snapshot` | Read all open orders in native price and FIFO order with remaining lots and original owners. |
| `cancel` | Cancel by ID. Return `Reject::Inactive` on an inactive order. |
| `reduce` | Remove the given lots. Check that a partial reduction retains priority. |
| `replace` | Validate before changing priority. Size is absolute. Return immediate fills. |
| `clear` | Reset this symbol. |

Report actual queue differences. Throw exceptions on translation errors.
Keep stdout for Tracebook. The Python adapter handles the wire protocol,
snapshots and hashing. It supports FIFO limit orders without self-trade prevention.

Rebuild after editing. You can put method definitions in `engine.cpp`.
For external headers or a position-independent static library, use
`python build.py -I ../include --archive ../lib/libbook.a`. Set `CXX` to
select a compiler. Run `python build.py --help` for optional header pins.
Rebuild when dependencies change. The stale-build check tracks this
project's C++ sources only.

```sh
python test_engine.py
tracebook doctor . --candidate python adapter.py
```
