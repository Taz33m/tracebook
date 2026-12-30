"""Package a typed Python binding and a native test entry point."""

from importlib.resources import files


def render() -> dict[str, bytes]:
    return {
        "test_engine.py": files(__name__).joinpath("tests.py").read_bytes(),
        "engine.py": files(__name__).joinpath("engine.py").read_bytes(),
        "README.md": _GUIDE.encode(),
        ".gitignore": b"__pycache__/\n.venv/\n",
    }


_GUIDE = """# Connect a Python engine

Start in [GETTING_STARTED.md](GETTING_STARTED.md). Use the Python environment
where you installed Tracebook. No matching engine is bundled here.

Run `python test_engine.py` for local subtests while editing. Use `doctor` to
include process startup, the handshake, protocol framing and clean shutdown.

Edit `engine.py` and import `applied` and `rejected` from
`tracebook.scaffold.runtime`. A successful command returns `applied()` or
`applied(*fills)` in execution order. For a native rejection return
`rejected("ORDER_NOT_ACTIVE")` or the appropriate code. Unexpected engine
exceptions are adapter errors. Reserve stdout for the existing wire loop.

Build each execution with `self.fill(symbol, buy_id, sell_id, price, size)`.
Build resting orders with `self.resting(source_id, owner, price, remaining)`.
Keep prices and quantities as decimal strings, integers or Decimals. The
helpers apply output rounding. Use your own native tick and lot conversions
on submission.

Return one `BookSnapshot(symbol, bids, asks)` for each open book, including
empty ones. Use tuples in native price and priority order. The binding sorts
symbols and calculates the canonical hash and count. Each check starts a new
engine process. Override `close()` if the native client needs cleanup.
"""
